// BNG2.pl's operators `**`, `!`, `~` and `~=`, respelled for the engine. See
// bng2_operators.hpp.

#include "bng2_operators.hpp"

#include "bngsim/utf8.hpp"
#include "seed_count_rounding.hpp" // detail::make_temp_xml_path
#include "tfun_paths.hpp"          // detail: tags, attributes and entities

#include <algorithm>
#include <fstream>
#include <iterator>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace bngsim::bng2 {

namespace {

constexpr std::size_t kNone = std::string::npos;

bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}
bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_name_start(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
bool is_word(char c) { return is_name_start(c) || is_digit(c); }

// The index of the quote that closes the one at `i`, or the text's length.
std::size_t closing_quote(const std::string &s, std::size_t i) {
    const std::size_t close = s.find(s[i], i + 1);
    return close == std::string::npos ? s.size() : close;
}

// The first of the four operators in `s`, and where it stands; none is "".
std::pair<std::string_view, std::size_t> first_operator(const std::string &s) {
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '\'' || c == '"') {
            i = closing_quote(s, i); // a table's file may be '~/doses.tfun'
        } else if (c == '*' && i + 1 < s.size() && s[i + 1] == '*') {
            return {"**", i};
        } else if (c == '~') {
            return {i + 1 < s.size() && s[i + 1] == '=' ? "~=" : "~", i};
        } else if (c == '!') {
            // `!=`, and `! =`, which the engine joins into it.
            std::size_t j = i + 1;
            while (j < s.size() && is_space(s[j])) {
                ++j;
            }
            if (j == s.size() || s[j] != '=') {
                return {"!", i};
            }
            i = j;
        }
    }
    return {"", kNone};
}

// Past the number at `i`: digits with a point, and an exponent marked by e or E.
std::size_t past_number(const std::string &s, std::size_t i) {
    while (i < s.size() && is_digit(s[i])) {
        ++i;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        while (i < s.size() && is_digit(s[i])) {
            ++i;
        }
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        std::size_t j = i + 1;
        if (j < s.size() && (s[j] == '+' || s[j] == '-')) {
            ++j;
        }
        if (j < s.size() && is_digit(s[j])) {
            i = j;
            while (i < s.size() && is_digit(s[i])) {
                ++i;
            }
        }
    }
    return i;
}

bool starts_number(const std::string &s, std::size_t i) {
    return i < s.size() &&
           (is_digit(s[i]) || (s[i] == '.' && i + 1 < s.size() && is_digit(s[i + 1])));
}

// Whether the exponent at `i` is an odd whole number and nothing more, which
// makes `(-2)^3` and `-(2^3)` the same number.
bool is_odd_exponent(const std::string &s, std::size_t i) {
    const auto past_spaces = [&s](std::size_t j) {
        while (j < s.size() && is_space(s[j])) {
            ++j;
        }
        return j;
    };
    i = past_spaces(i);
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) {
        i = past_spaces(i + 1);
    }
    const std::size_t begin = i;
    while (i < s.size() && is_digit(s[i])) {
        ++i;
    }
    // Past 15 digits a double may be even where the text is odd.
    if (i == begin || i - begin > 15 || (s[i - 1] - '0') % 2 == 0) {
        return false;
    }
    const std::size_t next = past_spaces(i);
    return next == s.size() || !(is_word(s[next]) || s[next] == '.' || s[next] == '^' ||
                                 s[next] == '(' || s.compare(next, 2, "**") == 0);
}

// The number of a `-2^k` in `s`, a text with none of the four operators, whose
// value depends on where the brackets go; "" if it has none. One straight after
// a `^`, as in `a^-2^k`, has lost none: every BNG2.pl writes `(a^-2)^k` or
// `a^(-2^k)`, so that is a chain like `a^b^c`, which has the engine's grouping.
// It reads no grammar: the engine takes more than BNG2.pl's.
std::string lone_negative_base(const std::string &s) {
    bool after_operand = false; // a `-` there is a subtraction
    bool minus = false;         // whether one signs the operand that comes next
    bool exponent = false;      // whether that operand follows a `^`
    for (std::size_t i = 0; i < s.size();) {
        const char c = s[i];
        if (is_space(c)) {
            ++i;
        } else if (starts_number(s, i)) {
            const std::size_t end = past_number(s, i);
            std::size_t next = end;
            while (next < s.size() && is_space(s[next])) {
                ++next;
            }
            if (minus && !exponent && next < s.size() && s[next] == '^' &&
                !is_odd_exponent(s, next + 1)) {
                return s.substr(i, end - i);
            }
            i = end;
            after_operand = true;
            minus = false;
            exponent = false;
        } else if (is_name_start(c)) {
            const std::size_t begin = i;
            while (i < s.size() && is_word(s[i])) {
                ++i;
            }
            after_operand = true;
            for (const std::string_view word : {"and", "or", "not", "xor", "nand", "nor", "xnor"}) {
                after_operand = after_operand && s.compare(begin, i - begin, word) != 0;
            }
            minus = false;
            exponent = false;
        } else if (c == '\'' || c == '"') {
            i = std::min(closing_quote(s, i) + 1, s.size());
            after_operand = true;
            minus = false;
            exponent = false;
        } else {
            const bool sign = (c == '-' || c == '+') && !after_operand;
            exponent = c == '^' || (sign && exponent);
            minus = sign && (minus || c == '-');
            after_operand = c == ')' || c == ']' || c == '}';
            ++i;
        }
    }
    return "";
}

// What to do about a file's `-2^k`, after a message that shows both readings.
constexpr const char *kLostBrackets =
    "BNG2.pl 2.9.3 leaves the brackets of the first out: write its file again with BNG2.pl "
    "2.9.5 or later. In any other file, put in the brackets that are meant";

// Reads a text in BNG2.pl's grammar and notes the changes that spell it for the
// engine. The brackets and calls being read are on a stack of its own, so no
// text runs the thread's out.
class Respeller {
  public:
    // With `lost_only`, for a text with none of the four operators, a negative
    // number raised to a power gets its brackets and every other part that has
    // two readings is left to the engine, as in any such text.
    Respeller(const std::string &text, NotAs not_as, NegativeBase negative_base,
              bool lost_only = false)
        : s_(text), not_as_(not_as), negative_base_(negative_base), lost_only_(lost_only),
          opens_(text.size() + 1), closes_(text.size() + 1) {}

    std::string run() {
        frames_.emplace_back(/*call=*/false);
        for (;;) {
            i_ = past_spaces(i_);
            Frame &f = frames_.back();
            if (f.wants_operand) {
                operand(f);
            } else if (i_ == s_.size() && frames_.size() == 1) {
                finish_chain(f);
                return spelled();
            } else {
                after_operand(f);
            }
        }
    }

  private:
    // An operand with the powers it is raised to.
    struct Chain {
        // Each operand's first character, a sign or a `!` before it included,
        // and the one past its last. The first is the base.
        std::vector<std::pair<std::size_t, std::size_t>> operands;
        std::size_t begin = kNone; // of the operand being read; kNone before it
        std::string closers;       // of the `!` and `~` before it
        bool starred = false;      // whether one of the powers is `**`
    };
    // The text between a bracket and the one that closes it, or the whole.
    struct Frame {
        explicit Frame(bool is_call) : call(is_call) {}
        bool call;
        bool wants_operand = true;
        bool has_argument = false; // whether a call has one yet
        std::size_t begin = kNone; // of its text, or of a call's argument
        bool after_or = false;     // whether an `||` stands in it so far
        Chain chain;
    };
    struct Replacement {
        std::size_t begin;
        std::size_t end;
        std::string text;
    };

    [[noreturn]] void fail() const {
        std::string where;
        if (i_ >= s_.size()) {
            where = "the expression ends too soon";
        } else {
            const std::size_t n = utf8_char_length(s_, i_);
            where = "BNG2.pl's grammar has no place for the '" +
                    shown_as_utf8(s_.substr(i_, n == 0 ? 1 : n)) + "' at character " +
                    std::to_string(i_ + 1);
        }
        throw OperatorError(OperatorError::Kind::kNotRead,
                            "'" + shown_as_utf8(s_) + "' uses BNG2.pl's operator '" +
                                std::string(first_operator(s_).first) +
                                "', but is not an expression BNG2.pl reads: " + where);
    }

    // BNG2.pl takes D, F and G for the marker of a number's exponent too, and
    // Perl then reads `1D3` as 1.
    void refuse_exponent_marker(std::size_t begin) const {
        std::size_t end = i_;
        if (end == s_.size() || std::string_view("dDfFgG").find(s_[end]) == kNone) {
            return;
        }
        ++end;
        if (end < s_.size() && (s_[end] == '+' || s_[end] == '-')) {
            ++end;
        }
        if (end == s_.size() || !is_digit(s_[end])) {
            return;
        }
        while (end < s_.size() && is_digit(s_[end])) {
            ++end;
        }
        if (end < s_.size() && is_word(s_[end])) {
            return; // not a number to BNG2.pl either
        }
        throw OperatorError(OperatorError::Kind::kNotRead,
                            "'" + shown_as_utf8(s_) + "' uses BNG2.pl's operator '" +
                                std::string(first_operator(s_).first) +
                                "', and the exponent of its number '" +
                                s_.substr(begin, end - begin) + "' is not marked by e or E");
    }

    [[noreturn]] void two_readings(const std::string &part, const std::string &bng2,
                                   const std::string &engine, bool lost = false) const {
        throw OperatorError(OperatorError::Kind::kTwoReadings,
                            "'" + shown_as_utf8(s_) + "' uses BNG2.pl's operator '" +
                                std::string(first_operator(s_).first) + "', and its '" +
                                shown_as_utf8(part) + "' has two readings: to BNG2.pl " + bng2 +
                                ", and to BNGsim " + engine + ". " +
                                (lost ? kLostBrackets : "Write the brackets it is meant to have"));
    }

    std::size_t past_spaces(std::size_t i) const {
        while (i < s_.size() && is_space(s_[i])) {
            ++i;
        }
        return i;
    }

    // One piece of an operand: a sign, a `!` or `~`, a number, a name, or the
    // bracket that opens a group or a call.
    void operand(Frame &f) {
        if (i_ == s_.size()) {
            fail();
        }
        const char c = s_[i_];
        if (c == ')') {
            // `f()`, a call with no arguments.
            if (!f.call || f.has_argument || f.chain.begin != kNone) {
                fail();
            }
            close();
            return;
        }
        const std::size_t begin = i_;
        if (c == '-' || c == '+') {
            ++i_;
        } else if (c == '!' || c == '~') {
            const std::size_t next = past_spaces(i_ + 1);
            if (next < s_.size() && s_[next] == '=') {
                fail();
            }
            // Apart from a word written against it, as in `x and!y`.
            const std::string gap = i_ > 0 && is_word(s_[i_ - 1]) ? " " : "";
            if (not_as_ == NotAs::kEqualsZero) {
                replacements_.push_back({i_, next, gap + "("});
                f.chain.closers += "==0)";
            } else if (next < s_.size() && s_[next] == '(') {
                replacements_.push_back({i_, next, gap + "not"}); // `!(a>b)` is `not(a>b)`
            } else {
                replacements_.push_back({i_, next, gap + "not("});
                f.chain.closers += ")";
            }
            i_ = next;
        } else if (is_digit(c) || (c == '.' && i_ + 1 < s_.size() && is_digit(s_[i_ + 1]))) {
            number();
            finish_operand(f, begin);
            return;
        } else if (is_name_start(c)) {
            name(f, begin);
            return;
        } else if (c == '(') {
            begin_operand(f, begin);
            ++i_;
            frames_.emplace_back(/*call=*/false); // `f` may have moved
            return;
        } else {
            fail();
        }
        begin_operand(f, begin);
    }

    static void begin_operand(Frame &f, std::size_t begin) {
        if (f.chain.begin == kNone) {
            f.chain.begin = begin;
        }
        if (f.begin == kNone) {
            f.begin = begin;
        }
    }

    void finish_operand(Frame &f, std::size_t begin) {
        begin_operand(f, begin);
        closes_[i_] += f.chain.closers;
        f.chain.closers.clear();
        f.chain.operands.emplace_back(f.chain.begin, i_);
        f.chain.begin = kNone;
        f.wants_operand = false;
        f.has_argument = true;
    }

    // Digits with a point, and an exponent marked by e or E. A number that a
    // letter runs into is refused.
    void number() {
        const std::size_t begin = i_;
        i_ = past_number(s_, i_);
        if (s_.find_first_of("eE", begin) >= i_) {
            refuse_exponent_marker(begin);
        }
        if (i_ < s_.size() && (is_word(s_[i_]) || s_[i_] == '.')) {
            fail();
        }
    }

    void name(Frame &f, std::size_t begin) {
        while (i_ < s_.size() && is_word(s_[i_])) {
            ++i_;
        }
        const std::size_t open = past_spaces(i_);
        if (open == s_.size() || s_[open] != '(') {
            finish_operand(f, begin);
            return;
        }
        const std::string_view called = std::string_view(s_).substr(begin, i_ - begin);
        i_ = open + 1;
        if (called == "tfun" || called == "TFUN") {
            // A table's data and file are not an expression.
            past_table();
            finish_operand(f, begin);
            return;
        }
        begin_operand(f, begin);
        frames_.emplace_back(/*call=*/true); // `f` may have moved
    }

    // From inside a table function's bracket to past the one that closes it.
    void past_table() {
        std::size_t depth = 1;
        for (; i_ < s_.size(); ++i_) {
            const char c = s_[i_];
            if (c == '\'' || c == '"') {
                i_ = closing_quote(s_, i_);
                if (i_ == s_.size()) {
                    break;
                }
            } else if (c == '(') {
                ++depth;
            } else if (c == ')' && --depth == 0) {
                ++i_;
                return;
            }
        }
        fail();
    }

    // What follows an operand: a binary operator, a `,` or a `)`.
    void after_operand(Frame &f) {
        if (i_ == s_.size()) {
            fail();
        }
        if (s_[i_] == ')') {
            if (frames_.size() == 1) {
                fail();
            }
            finish_chain(f);
            close();
            return;
        }
        if (s_[i_] == ',') {
            if (!f.call) {
                fail();
            }
            finish_chain(f);
            f.begin = kNone;
            f.after_or = false;
            f.wants_operand = true;
            ++i_;
            return;
        }
        const std::string_view op = binary_operator();
        if (op.empty()) {
            fail();
        }
        const std::size_t at = i_;
        i_ += op.size();
        f.wants_operand = true;
        if (op == "**" || op == "^") {
            if (op == "**") {
                f.chain.starred = true;
                replacements_.push_back({at, i_, "^"});
            }
            return;
        }
        finish_chain(f);
        if (op == "~=") {
            replacements_.push_back({at, i_, "!="});
        } else if (op == "||" || op == "or") {
            f.after_or = true;
        } else if (f.after_or && !lost_only_ && (op == "&&" || op == "and")) {
            two_readings(s_.substr(f.begin, i_ - f.begin) + "...", "the '||' comes first",
                         "the '&&' does");
        }
    }

    // Pops the bracket that `)` at the cursor closes, and reads what it holds
    // as an operand of the level outside it.
    void close() {
        ++i_;
        frames_.pop_back();
        finish_operand(frames_.back(), frames_.back().chain.begin);
    }

    // The binary operator at the cursor, or "". BNG2.pl writes `&&` and `||`
    // into the XML as `and` and `or`.
    std::string_view binary_operator() const {
        for (const std::string_view op :
             {"**", "~=", "!=", "==", ">=", "<=", "&&", "||", "^", "*", "/", "+", "-", "<", ">"}) {
            if (s_.compare(i_, op.size(), op) == 0) {
                return op;
            }
        }
        for (const std::string_view word : {"and", "or"}) {
            const std::size_t end = i_ + word.size();
            if (s_.compare(i_, word.size(), word) == 0 && (end == s_.size() || !is_word(s_[end]))) {
                return word;
            }
        }
        return "";
    }

    // The brackets a chain of powers needs for the engine to group it as
    // BNG2.pl does: a sign with the base, and the powers from the left. Only
    // BNG2.pl has `**`, so its grouping is the one a chain with a `**` has. One
    // of `^` alone has the engine's in every other text, and is refused where
    // that is not BNG2.pl's.
    void finish_chain(Frame &f) {
        const Chain chain = std::exchange(f.chain, Chain{});
        const auto &operands = chain.operands;
        const std::size_t powers = operands.size() - 1;
        if (powers == 0) {
            return;
        }
        const std::size_t begin = operands.front().first;
        if (chain.starred) {
            group_from_the_left(chain, /*sign=*/s_[begin] == '-' || s_[begin] == '+');
            return;
        }
        // The base's minus, which a `+` may stand before: `+-a`.
        std::size_t sign = begin;
        while (s_[sign] == '+' || is_space(s_[sign])) {
            ++sign;
        }
        const bool minus = s_[sign] == '-';
        if (powers == 1 && (!minus || is_odd_exponent(s_, operands[1].first))) {
            return;
        }
        const bool negative_number = minus && starts_number(s_, past_spaces(sign + 1));
        if (negative_number && negative_base_ == NegativeBase::kBng2) {
            group_from_the_left(chain, /*sign=*/true);
            return;
        }
        if (lost_only_) {
            return;
        }
        // '(-a)^b' and '-(a^b)'; '(a^b)^c' and 'a^(b^c)'.
        const auto text = [&](std::size_t k) {
            return s_.substr(operands[k].first, operands[k].second - operands[k].first);
        };
        const std::string base = text(0);
        std::string bng2 = minus ? "(" + base + ")" : base;
        for (std::size_t k = 1; k <= powers; ++k) {
            bng2 = (k > 1 ? "(" + bng2 + ")" : bng2) + "^" + text(k);
        }
        std::string engine = text(powers);
        for (std::size_t k = powers; k-- > 1;) {
            engine = "(" + text(k) + "^" + engine + ")";
        }
        engine = (minus ? base.substr(sign + 1 - begin) : base) + "^" + engine;
        if (minus) {
            engine = "-(" + engine + ")";
        }
        two_readings(s_.substr(begin, operands.back().second - begin), "it is " + bng2, engine,
                     /*lost=*/negative_number && negative_base_ == NegativeBase::kRefuse);
    }

    // The brackets of BNG2.pl's grouping; `sign` says that the base has one.
    void group_from_the_left(const Chain &chain, bool sign) {
        const auto &operands = chain.operands;
        const std::size_t begin = operands.front().first;
        for (std::size_t k = sign ? 0 : 1; k + 1 < operands.size(); ++k) {
            opens_[begin] += '(';
            closes_[operands[k].second] += ')';
        }
    }

    std::string spelled() const {
        std::string out;
        out.reserve(s_.size() + 16);
        std::size_t next = 0; // of the replacements, which are in order
        for (std::size_t i = 0; i <= s_.size();) {
            out += closes_[i];
            out += opens_[i];
            if (next < replacements_.size() && replacements_[next].begin == i) {
                out += replacements_[next].text;
                i = replacements_[next].end;
                ++next;
            } else {
                if (i < s_.size()) {
                    out += s_[i];
                }
                ++i;
            }
        }
        return out;
    }

    const std::string &s_;
    const NotAs not_as_;
    const NegativeBase negative_base_;
    const bool lost_only_;
    std::size_t i_ = 0;
    std::vector<Frame> frames_;
    // What to write before the character at each index: what closes there comes
    // first.
    std::vector<std::string> opens_;
    std::vector<std::string> closes_;
    std::vector<Replacement> replacements_;
};

// Refuses `text`, which has none of the four operators and raises the negative
// `number` to a power with no brackets.
[[noreturn]] void refuse_lone_negative_base(const std::string &text, const std::string &number) {
    throw OperatorError(OperatorError::Kind::kTwoReadings,
                        "'" + shown_as_utf8(text) + "' has two readings: to BNG2.pl its '-" +
                            number + "^...' is (-" + number + ")^..., and to BNGsim -(" + number +
                            "^...). " + kLostBrackets);
}

// `text`, which has none of the four operators, with the brackets BNG2.pl 2.9.3
// leaves out of `(-2)^k`. RuleMonkey puts them in too, but not everywhere: it
// passes over a sign apart from its number, and any text outside BNG2.pl's
// grammar, and then runs `-(2^k)` with no error. So they are written here, and a
// text they cannot be written in is refused.
std::string with_lost_brackets(const std::string &text) {
    const std::string number = lone_negative_base(text);
    if (number.empty()) {
        return text;
    }
    try {
        std::string out = Respeller(text, NotAs::kEqualsZero, NegativeBase::kBng2,
                                    /*lost_only=*/true)
                              .run();
        if (lone_negative_base(out).empty()) {
            return out;
        }
    } catch (const OperatorError &) { // not in BNG2.pl's grammar
    }
    refuse_lone_negative_base(text, number);
}

} // namespace

bool has_operator(const std::string &text) { return first_operator(text).second != kNone; }

std::string respell(const std::string &text, NotAs not_as, NegativeBase negative_base) {
    if (has_operator(text)) {
        return Respeller(text, not_as, negative_base).run();
    }
    const std::string number =
        negative_base == NegativeBase::kRefuse ? lone_negative_base(text) : "";
    if (!number.empty()) {
        refuse_lone_negative_base(text, number);
    }
    return text;
}

std::optional<std::filesystem::path> write_respelled_xml(const std::string &src_xml_path,
                                                         XmlReader reader) {
    namespace fs = std::filesystem;
    namespace xml = bngsim::tfunpath::detail;
    const NegativeBase negative_base =
        reader == XmlReader::kRuleMonkey ? NegativeBase::kBng2 : NegativeBase::kRefuse;
    std::ifstream in(src_xml_path, std::ios::binary);
    if (!in) {
        return std::nullopt; // the engine says so
    }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    std::string out;
    std::size_t copied = 0;
    // Respells text[begin, end), the expression of `what`.
    const auto respell_at = [&](std::size_t begin, std::size_t end, const std::string &what,
                                bool parameter = false) {
        const auto written = xml::xml_unescape(text.substr(begin, end - begin));
        if (!written) {
            return;
        }
        std::string spelled;
        try {
            spelled = reader == XmlReader::kRuleMonkey && !parameter && !has_operator(*written)
                          ? with_lost_brackets(*written)
                          : respell(*written, NotAs::kEqualsZero, negative_base);
            if (parameter) {
                // Checked for two readings, and left as BNG2.pl wrote it.
                // RuleMonkey respells it, and has to see the `!`: BNG2.pl counts
                // a zero written `0.0` as true, so that `!x` is 0 for `x 0.0`,
                // where `(x==0)` is 1.
                return;
            }
        } catch (const OperatorError &e) {
            if (e.kind() == OperatorError::Kind::kNotRead) {
                // The engine refuses it: a parameter, which starts at BNG2.pl's
                // own number, once a change reaches it.
                return;
            }
            throw OperatorError(e.kind(), what + ": " + e.what());
        }
        if (spelled == *written) {
            return;
        }
        out.append(text, copied, begin - copied);
        out += xml::xml_escape(spelled);
        copied = end;
    };

    std::string function;     // the id of the one whose <Expression> comes next
    bool in_function = false; // between a <Function …> and its end tag
    std::size_t i = 0;
    while ((i = text.find('<', i)) != std::string::npos) {
        if (text.compare(i, 4, "<!--") == 0) {
            const std::size_t e = text.find("-->", i + 4);
            i = e == std::string::npos ? text.size() : e + 3;
            continue;
        }
        if (text.compare(i, 9, "<![CDATA[") == 0) {
            const std::size_t e = text.find("]]>", i + 9);
            i = e == std::string::npos ? text.size() : e + 3;
            continue;
        }
        if (xml::tag_named_at(text, i, "Function", /*closing=*/true)) {
            in_function = false;
            ++i;
            continue;
        }
        const char *tag = nullptr;
        for (const char *name : {"Parameter", "EnergyPattern", "Function", "Expression"}) {
            if (xml::tag_named_at(text, i, name)) {
                tag = name;
                break;
            }
        }
        if (tag == nullptr) {
            ++i;
            continue;
        }
        const std::string_view named = tag;
        std::size_t tag_end = 0;
        bool self_closing = false;
        const auto attrs =
            xml::read_attributes(text, i + 1 + named.size(), &tag_end, &self_closing);
        i = tag_end < text.size() ? tag_end + 1 : text.size();
        if (named == "Expression") {
            const std::size_t end = text.find('<', i);
            if (!self_closing && end != std::string::npos &&
                xml::tag_named_at(text, end, "Expression", /*closing=*/true)) {
                respell_at(i, end, "function '" + function + "'");
            } else if (!self_closing && in_function) {
                // A comment, a processing instruction, a CDATA section or an
                // element in the text. Both engines' readers take the text
                // beside one, or in one, and it has had no check for BNG2.pl's
                // operators: `-2^k` ran at the engine's reading with no error.
                // With a comment first, NFsim reads no expression and reported
                // the run without the function's column. (An <Expression>
                // that is no function's is not an expression the engines run.)
                throw OperatorError(OperatorError::Kind::kTwoReadings,
                                    "function '" + function +
                                        "': its <Expression> holds something other than "
                                        "text (a comment, a CDATA section, an element, "
                                        "or a < that is not written &lt;), or the file "
                                        "ends inside it, so it cannot be checked for the "
                                        "operators BNG2.pl and the engine read "
                                        "differently. Write the expression as plain "
                                        "text, as BNG2.pl does.");
            }
            continue;
        }
        const std::string_view wanted = named == "Parameter"       ? "expr"
                                        : named == "EnergyPattern" ? "expression"
                                                                   : "id";
        std::string id;
        for (const auto &a : attrs) {
            if (a.name == "id") {
                id = shown_as_utf8(text.substr(a.begin, a.end - a.begin));
            }
        }
        if (named == "Function") {
            function = id;
            in_function = !self_closing;
            continue;
        }
        if (named == "Parameter" && reader == XmlReader::kNfsim) {
            continue;
        }
        for (const auto &a : attrs) {
            if (a.name == wanted && a.quote != 0) {
                respell_at(a.begin, a.end,
                           (named == "EnergyPattern" ? "energy pattern '" : "parameter '") + id +
                               "'",
                           /*parameter=*/named == "Parameter");
            }
        }
    }
    if (copied == 0) {
        return std::nullopt;
    }
    out.append(text, copied, std::string::npos);

    const fs::path tmp = bngsim::seedround::detail::make_temp_xml_path();
    std::ofstream file(tmp, std::ios::binary);
    file << out;
    file.close();
    if (!file) {
        std::error_code ec;
        fs::remove(tmp, ec);
        throw std::runtime_error("cannot write a copy of '" + src_xml_path + "' to '" +
                                 tmp.string() + "'");
    }
    return tmp;
}

} // namespace bngsim::bng2
