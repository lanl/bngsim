// The time CVODES keeps in a held run, beside the run's own (issue #1836).

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

namespace bngsim {

// CVODES adds a step to its time, and far from 0 the doubles are too far apart for that: after a
// switch at t = 1e14 they are a 64th apart, and a step shorter than half of that leaves the time
// where it was. So each restart of a held run starts CVODES' time at 0 again, and this says which
// time of the run a time of the solver's stands for, and the other way about.
//
// The names in the held engine: `t` is a time of the run, `u` one on the solver's clock. The two
// are the same, to the bit, until the first restart.
//
// The run's time at `u` is the last double at or before it. So a condition on the time, which
// changes at a double T, changes at own(T) on the solver's clock and nowhere else, whether CVODES'
// root finder looks for it, the screen of its steps, or the search along the run's times. A state's
// crossing, though, is placed between two doubles of the run, and what the run restarts at there is
// not that crossing's time but the double before it: `past_` is by how much, and it is kept.
class SolverClock {
  public:
    // Where time `t` of the run is on the solver's clock.
    double own(double t) const { return moved_ ? (t - origin_) - past_ : t; }

    // The time of the run at `u`.
    double time(double u) const {
        if (!moved_ || !std::isfinite(u))
            return u;
        const double most = std::numeric_limits<double>::max();
        double t = std::min(origin_ + (u + past_), most);
        while (own(t) > u)
            t = std::nextafter(t, -most);
        for (double next = std::nextafter(t, most); next > t && own(next) <= u;
             next = std::nextafter(t, most))
            t = next;
        return t;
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
    double origin_ = 0.0;
    double past_ = 0.0;
    bool moved_ = false;
};

} // namespace bngsim
