#ifndef BNGSIM_BNG2_OPERATORS_HPP
#define BNGSIM_BNG2_OPERATORS_HPP

// The operators BNG2.pl takes in an expression, copies into the .net and the
// BNG XML as they are, and ExprTk does not have: `**` (power), `!` and `~`
// (not) and `~=` (not equal).
//
// respell() rewrites them where a text of one of those files enters bngsim, so
// that every reader past that point (the interpreter, the code generators, the
// switch and sensitivity analyses, the writers, NFsim and RuleMonkey) meets
// text it already reads. It is not part of src/expression.cpp, which RuleMonkey
// keeps a copy of, and text from Python (ModelBuilder) or from SBML does not
// come through here: neither is written in BNG2.pl's grammar.
//
// BNG2.pl's grammar (Expression.pm: readString, arrayToExpression) is not
// ExprTk's. A sign, `!` or `~` takes the one operand after it and binds more
// tightly than a power, so `-x**2` is `(-x)**2`; powers group from the left, so
// `a**b**c` is `(a**b)**c`; and `&&` and `||` are on one level. BNG2.pl 2.9.5
// and later bracket every operation inside another, which leaves nothing to
// that. 2.9.3 leaves off the brackets of a negative number: `-2**k`.

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>

namespace bngsim::bng2 {

// A text that holds one of the four operators and is not rewritten. what()
// quotes the text and says why.
class OperatorError : public std::runtime_error {
  public:
    enum class Kind {
        // Not an expression in BNG2.pl's grammar, or one with a number such as
        // `1D3`, which BNG2.pl takes and ExprTk does not. There is no reading of
        // it to give.
        kNotRead,
        // BNG2.pl and bngsim's engine group a part of it without one of the
        // four operators differently (`-a^b`, `a^b^c`, `a||b&&c`). The engine's
        // reading of that part is the one a text without the four operators
        // gets, so neither reading can be taken here without a wrong value for
        // someone. Or a negative number raised to a power with no brackets,
        // with or without one of the four (see NegativeBase).
        kTwoReadings,
    };
    OperatorError(Kind kind, const std::string &what) : std::runtime_error(what), kind_(kind) {}
    Kind kind() const { return kind_; }

  private:
    Kind kind_;
};

// Whether `text` holds one of the four operators, outside quotes.
bool has_operator(const std::string &text);

// How `!a` and `~a` are written. A model may have a symbol named `not`, and
// `not(a)` then calls it. The .net's loader refuses that by name, as it does any
// scalar called as a function. RuleMonkey reads it in a function as the product
// `not*a`, so what the network-free engines read has the other form, which no
// name changes.
// The .net has `not(a)`, because the switch analyses follow a comparison through
// a `not` and refuse one compared with a number.
enum class NotAs {
    kCall,       // not(a)
    kEqualsZero, // (a==0)
};

// What becomes of a negative number raised to a power with no brackets, `-2^k`.
// To BNG2.pl it is `(-2)^k`, and to the engine and to run_network `-(2^k)`.
// BNG2.pl 2.9.3 writes `(-2)^k` so, in the .net and in the XML; 2.9.5 and later
// write the brackets, as every version does for `-(2^k)` and `(-a)^k`. An odd
// whole number as the exponent gives both the same value, and is let through.
enum class NegativeBase {
    kRefuse, // a file's text, which may have lost its brackets
    kTyped,  // text a caller typed: as `-a^b` is
    kBng2,   // `(-2)^k`. In a text with none of the four it is left as it is, for
             // RuleMonkey, which reads one in a parameter's expr= so
};

// `text` with the four operators as the engine writes them, and brackets where
// BNG2.pl groups a power otherwise than the engine: `a**b` is `a^b`, `-a**b` is
// `(-a)^b`, `a**b**c` is `(a^b)^c`, and `a~=b` is `a!=b`. Everything else is
// copied, white space included, and a text with none of the operators is
// returned as it is. Throws OperatorError.
std::string respell(const std::string &text, NotAs not_as,
                    NegativeBase negative_base = NegativeBase::kRefuse);

// The engine a BNG XML is written for.
enum class XmlReader { kNfsim, kRuleMonkey };

// Write a temp copy of the BNG XML `src_xml_path` with the four operators
// respelled in a function's <Expression> and an energy pattern's expression=. A
// parameter's expr= is copied as it is: NFsim drops it (XmlParamTable respells
// the one it reads), and RuleMonkey, whose set_param reads it, respells it as
// BNG2.pl means it. NFsim reads `-2^k` as `-(2^k)`, so for NFsim it is refused.
// For RuleMonkey, which reads most of them as BNG2.pl does, it gets its brackets,
// and is refused in a function or an energy pattern where BNG2.pl's grammar does
// not read the text around it. Both read `-a^b` and `a^b^c` as ExprTk does, so
// those are refused beside one of the four, for RuleMonkey in a parameter's expr=
// too. The caller removes the copy. nullopt when there is nothing to rewrite, or
// no file to read, which the engine reports.
//
// Throws std::runtime_error where the copy cannot be written, and OperatorError,
// naming the function, energy pattern or parameter, where an expression has two
// readings. One that is not read (kNotRead) is copied as it is, for the engine
// to refuse: a function or an energy pattern as it loads, and a parameter, which
// starts at the number in value=, once a change reaches it.
std::optional<std::filesystem::path> write_respelled_xml(const std::string &src_xml_path,
                                                         XmlReader reader);

} // namespace bngsim::bng2

#endif // BNGSIM_BNG2_OPERATORS_HPP
