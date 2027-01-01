// The time CVODES keeps in a held run, beside the run's own (issue #1836).

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

namespace bngsim {

// CVODES adds a step to its time, and far from 0 the doubles are too far apart for that: after a
// switch at t = 1e14 they are a 64th apart, and a step shorter than half of that leaves the time
// where it was. So each restart of a held run starts CVODES' time at 0 again, as its start does
// where that is not at 0 (CvodesIntegrator::count_from_the_start, issue #1929), and this says which
// time of the run a time of the solver's stands for, and the other way about.
//
// The names in the held engine: `t` is a time of the run, `u` one on the solver's clock. The two
// are the same, to the bit, until the first of these.
//
// The run's time at `u` is the last double at or before it, and own(T) is the first `u` that is not
// before T, both of the exact sum. So a condition on the time, which changes at a double T, changes
// at own(T) on the solver's clock and nowhere else, whether CVODES' root finder looks for it, the
// screen of its steps, or the search along the run's times. A state's crossing, though, is placed
// between two doubles of the run, and what the run restarts at there is not that crossing's time
// but the double before it: `past_` is by how much, and it is kept.
class SolverClock {
  public:
    // Where time `t` of the run is on the solver's clock.
    double own(double t) const {
        if (!moved_ || !std::isfinite(t - origin_))
            return moved_ ? t - origin_ : t;
        const auto [u, rest] = sum(t, -origin_, -past_);
        return rest > 0.0 ? std::nextafter(u, std::numeric_limits<double>::infinity()) : u;
    }

    // The time of the run at `u`. The screen of a step asks it at each point it reads, so this has
    // no branch that goes either way: `past_` is less than a double, which leaves `t` and the two
    // beside it. What is left over of the sum is compared with 0 and with the double after `t`, and
    // the one comparison that rounding can decide is left to time_of_any().
    double time(double u) const {
        if (!moved_)
            return u;
        const auto [t, rest] = add(u, origin_);
        const double over = past_ - (neighbour(t, 1) - t);
        const double to_next = over + rest;
        if (!(t > 0.0) || !(over < 0.0) || to_next == 0.0)
            return time_of_any(u);
        return neighbour(t, int{to_next > 0.0} - int{rest + past_ < 0.0});
    }

    // The solver starts at 0 where it stood at `u`, at time `t` of the run.
    void restart(double t, double u) {
        const double past = u - own(t);
        origin_ = t;
        past_ = past > 0.0 ? past : 0.0;
        moved_ = true;
    }

    // Whether the solver's times are not the run's.
    bool moved() const { return moved_; }

  private:
    double time_of_any(double u) const {
        if (!std::isfinite(u))
            return u;
        const double most = std::numeric_limits<double>::max();
        if (!std::isfinite(u + origin_))
            return std::copysign(most, u);
        const auto [t, rest] = sum(u, origin_, past_);
        return rest < 0.0 ? std::nextafter(t, -most) : t;
    }

    // The double `by` places after t, for t > 0.
    static double neighbour(double t, int by) {
        std::int64_t bits = 0;
        std::memcpy(&bits, &t, sizeof bits);
        bits += by;
        std::memcpy(&t, &bits, sizeof bits);
        return t;
    }

    // a + b, and what is left over of the exact sum.
    static std::pair<double, double> add(double a, double b) {
        const double s = a + b;
        const double b_in_s = s - a;
        return {s, (a - (s - b_in_s)) + (b - b_in_s)};
    }
    // The double nearest a + b + c, and a number with the sign of what is left over.
    static std::pair<double, double> sum(double a, double b, double c) {
        const auto [ab, ab_rest] = add(a, b);
        const auto [abc, abc_rest] = add(ab, c);
        const auto [rests, least] = add(ab_rest, abc_rest);
        const auto [s, rest] = add(abc, rests);
        return {s, rest + least};
    }

    double origin_ = 0.0;
    double past_ = 0.0;
    bool moved_ = false;
};

} // namespace bngsim
