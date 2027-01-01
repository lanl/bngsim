// A strict trigger beside its non-strict twin. See held_strict_twins.hpp.

#include "held_strict_twins.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace bngsim::held {

namespace {

// The model a little before (t, x): on CVODES' last step where that spans the time, and along the
// flows elsewhere.
class Before {
  public:
    Before(EventModel &model, const SolverSteps &solver, double t, const double *x)
        : m_(model), solver_(solver), t_(t), x_(x, x + model.ns), h_(solver.last_step()),
          now_(solver.current_time()),
          on_step_(solver.ctx != nullptr
                       ? N_VNew_Serial(static_cast<sunindextype>(model.ns), solver.ctx)
                       : nullptr) {}

    void go(double d) {
        const double tb = t_ - d;
        const double ub = m_.data.clock.own(tb);
        if (solver_.cvode_mem != nullptr && static_cast<N_Vector>(on_step_) != nullptr &&
            h_ != 0.0 && ub >= now_ - std::fabs(h_) && ub <= now_ &&
            CVodeGetDky(solver_.cvode_mem, ub, 0, on_step_) == CV_SUCCESS) {
            m_.at(tb, on_step_.data());
            return;
        }
        if (f_.empty())
            f_ = m_.flows(t_, x_.data());
        std::vector<double> xb(x_);
        for (std::size_t si = 0; si < xb.size(); ++si)
            xb[si] = x_[si] - d * f_[si];
        m_.at(tb, xb.data());
    }
    void back_to_now() { m_.at(t_, x_.data()); }
    double shortest() const { return smallest_probe(t_, h_); }

  private:
    EventModel &m_;
    const SolverSteps &solver_;
    const double t_;
    const std::vector<double> x_;
    const double h_; // CVODES' last step, and where it ended on its own clock
    const double now_;
    NVectorGuard on_step_;
    std::vector<double> f_;
};

// Whether the residual of event `ei` comes to its threshold there as a line does, from where its
// `twin` was false: they cross it, and do not leave it.
bool crosses(EventModel &model, Before &before, int ei, int twin) {
    const double g0 = model.residual(ei);
    double d = before.shortest();
    bool found = false;
    for (int k = 0; k <= kHeldProbeDoublings && !found; ++k, d *= 2.0) {
        before.go(d);
        const bool twin_before = model.trigger(twin);
        const double g1 = model.residual(ei);
        before.go(2.0 * d);
        const double g2 = model.residual(ei);
        const double d1 = g0 - g1;
        const double d2 = g1 - g2;
        found = !twin_before && d1 * d2 > 0.0 &&
                std::fabs(d1 - d2) <= 0.5 * std::max(std::fabs(d1), std::fabs(d2));
    }
    before.back_to_now();
    return found;
}

} // namespace

void StrictTwins::find(EventModel &model, const SolverSteps &solver, const std::vector<int> &risers,
                       double t, const double *x) {
    std::vector<int> pairable;
    for (const int ei : risers)
        if (!model.resizes(ei))
            pairable.push_back(ei);
    const std::vector<std::pair<int, int>> beside = model.model.strict_beside_non_strict(pairable);
    if (beside.empty())
        return;
    Before before(model, solver, t, x);
    for (const auto &[ei, twin] : beside)
        if (crosses(model, before, ei, twin))
            pairs_.emplace_back(ei, twin);
    if (pairs_.empty())
        return;
    waits_.assign(static_cast<std::size_t>(model.n_events), false);
    residual_.assign(static_cast<std::size_t>(model.n_events), 0.0);
    for (const auto &pair : pairs_) {
        waits_[static_cast<std::size_t>(pair.first)] = true;
        residual_[static_cast<std::size_t>(pair.first)] = model.residual(pair.first);
    }
}

} // namespace bngsim::held
