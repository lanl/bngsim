// Where a held run goes from an instant whose own flows do not say: a step a little past it, and
// the flows it goes on with from a place where the branches it holds give none (contract D8).

#pragma once

#include "integrator.hpp"

#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// The state a run comes to a moment after (t, x), on the branches now set: one step of the
// three-stage Radau IIA method, whose stages are taken again from the flows they lead to until they
// stay the same. It reads the flows only past `t`. A pool that fills from another that is filling
// itself, both from nothing, has its own amount there, h^2/2 where the first has h.
class StepAhead {
  public:
    // `s`: the columns there, null for none. `f`, `fs`: the flows to begin with, all finite.
    StepAhead(Integrator &integ, double t, const double *x, const double *s, std::vector<double> f,
              std::vector<double> fs);

    // Goes `h` past `t`, from the flows found by the step before. A flow with no value at a stage
    // is left as it was. Whether all have one there and stay the same.
    bool go(double h);

    // The state there, and its columns.
    const std::vector<double> &x() const { return x_; }
    const std::vector<double> &s() const { return s_; }
    const std::vector<double> &f() const { return f_.back(); }
    const std::vector<double> &fs() const { return fs_.back(); }

  private:
    Integrator &integ_;
    const double t_;
    const double *const x0_;
    const double *const s0_;
    // At each stage, the last of them the end of the step.
    std::vector<std::vector<double>> f_;
    std::vector<std::vector<double>> fs_;
    std::vector<double> x_;
    std::vector<double> s_;
};

// A run holds the side of each switch past an instant (D1), and at the instant itself that branch
// can have no value: `if(A + B > 0, A/(A + B), 0)` is 0/0 where both pools are empty, though a
// moment after they begin to fill it is the share of what comes in. And `if(time > on, (time -
// on)^(-0.3), 0)` grows without end toward `on`, though what it adds up to is finite.
//
// So each flow that is not finite at (t, x) is read a little later along the run's own path, closer
// and closer. One that tends to a number takes that number. One that grows, but slowly enough for
// its integral to be finite, is taken as 0. Any other stays as it is, for the run to be refused.
//
// Nor can the solver make a first step of its own from there. Its first guess leaves an empty pool
// that fills through another where it is, and it reads a rate that grows at the instant itself once
// its steps are short enough. So it is given one.

// Puts in `f`, the flows at (t, x), and in `fs`, those of the columns `s` or null, the limit of
// each entry that is not finite and has one. With `to_start`, an entry that grows with a finite
// integral is 0. `span`: how long the run still has. Returns the first steps to choose from, the
// best first, and then the shortest.
std::vector<FirstStep> read_first_flows(Integrator &integ, double t, double span, const double *x,
                                        const double *s, bool to_start, std::vector<double> &f,
                                        std::vector<double> *fs);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
