// A smooth function of the time, read over whole stretches of it at once: where it stands still,
// or nearly so, and then moves (contract G2). python/bngsim/_smooth_terms.py says what such a term
// is, and where the stops go.

#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace bngsim {

// The least and the most a value can be.
struct Range {
    double lo;
    double hi;
};

class SmoothTerm {
  public:
    // One operation of a term: the time ("t"), a constant ("value"), or a function of the values
    // of earlier ones, at the places `reads`.
    struct Op {
        std::string what;
        double value = 0.0;
        std::vector<int> reads;
    };

    // A move of a term that was slow before it: when it began, and when it was half way.
    struct Move {
        double left;
        double half_way;
    };

    struct Reading {
        std::vector<Move> moves;
        std::size_t stretches = 0; // read
        std::size_t unread = 0;    // that may hold a move, past the most that are read
    };

    // Each operation of `ops` after those it reads, the term last.
    explicit SmoothTerm(const std::vector<Op> &ops);

    // The names of the operations a term can hold.
    static std::vector<std::string> functions();

    // The value of each operation that does not read the time, and NaN for one that does.
    std::vector<double> constants() const;

    // The term's value at a time.
    double at(double t) const;

    // How far the term can be, at most, from the line between its values at the ends of a stretch.
    double off(double lo, double hi) const;

    // The term's moves from `a` to `b`, or, of one that goes on so for ever, those of the second
    // of three such spans, which are whole.
    Reading read(double a, double b, bool repeats) const;

  private:
    struct Function;
    struct Step {
        const Function *function; // null for the time
        int first;                // of what it reads, in `reads_`
        int count;
        int place;
    };
    class Reader;

    static const Function kFunctions[];

    std::vector<Range> values_; // of the constants, each at its operation's place
    std::vector<int> reads_;
    std::vector<Step> steps_; // the operations that read the time
};

} // namespace bngsim
