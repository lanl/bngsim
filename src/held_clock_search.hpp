// The first crossing of a function of the time alone between two instants (contract D11).

#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// Nothing bounds a step by how fast a condition on the time turns, so `sin(time()^2) > 0` may
// cross many times in one. The function is read at many places (clock_places), and a part between
// two of them is looked at again, at kHeldClockParts places, while the function bends enough there
// to cross unseen.
class ClockSearch {
  public:
    // `value` is the function, and `off` says whether a value of it is past zero, from the side
    // the run has it on. No part narrower than `narrowest` is looked at again.
    ClockSearch(std::function<double(double)> value, std::function<bool(double)> off,
                double narrowest);

    // The first double after `t[0]`, up to the last of `t`, at which the function is off its side,
    // and what it reads there. It reads `g` at the places `t`.
    struct Crossing {
        double t;
        double g;
    };
    std::optional<Crossing> first(const std::vector<double> &t, const std::vector<double> &g);

  private:
    struct Part {
        double lo;
        double g_lo;
        double hi;
        double g_hi;
    };
    // The first part with one crossing in it and none before: of `whole`, and of what lies
    // between the places `t`.
    std::optional<Part> first_in(const Part &whole);
    std::optional<Part> first_between(const std::vector<double> &t, const std::vector<double> &g);
    void close_in(Part &crossing);
    bool may_hide_one(const Part &part, double bend) const;

    const std::function<double(double)> value_;
    const std::function<bool(double)> off_;
    const double narrowest_;
    std::size_t readings_ = 0;
};

// `n` + 1 places from `a` to `b`, both among them, scattered about even ones: a ripple whose
// period fits an even spacing, or any other regular one, would read as a straight line.
std::vector<double> clock_places(double a, double b, std::size_t n);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
