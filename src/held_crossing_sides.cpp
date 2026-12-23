// A rooted event found on its threshold. See held_crossing_sides.hpp.

#include "held_crossing_sides.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace bngsim::held {

EventRoots::EventRoots(const HeldPlan &plan, int n_events)
    : plan_(plan), index_(static_cast<std::size_t>(n_events), -1) {
    for (std::size_t k = 0; k < plan_.event_roots.size(); ++k) {
        const int ei = plan_.event_roots[k].event_idx;
        if (ei >= 0 && ei < n_events)
            index_[static_cast<std::size_t>(ei)] = static_cast<int>(k);
    }
}

const EventRoots::Entry *EventRoots::of(int ei) const {
    const int k = index_[static_cast<std::size_t>(ei)];
    if (k < 0 || runtime == nullptr || static_cast<std::size_t>(k) >= runtime->event_roots.size())
        return nullptr;
    return &runtime->event_roots[static_cast<std::size_t>(k)];
}

double EventResiduals::of(int ei) const {
    const EventRoots::Entry *root = roots_.of(ei);
    if (root != nullptr && root->has_residual && root->residual_id >= 0)
        return m_.eval.evaluate(root->residual_id);
    return m_.residual(ei);
}

const std::vector<double> &EventResiduals::flows() {
    if (flows_.empty()) {
        flows_ = m_.flows(t_, x_);
        m_.at(t_, x_);
    }
    return flows_;
}

double EventResiduals::drift(int ei) {
    const EventRoots::Entry *root = roots_.of(ei);
    if (root == nullptr || !root->has_residual)
        return 0.0;
    const std::vector<double> &f = flows();
    const auto &gx = roots_.planned(ei).gx;
    double rate = root->gt_id >= 0 ? m_.eval.evaluate(root->gt_id) : 0.0;
    for (std::size_t k = 0; k < gx.size(); ++k) {
        const int sp = gx[k].species;
        if (sp >= 0 && sp < m_.ns)
            rate += m_.eval.evaluate(root->gx_ids[k]) * f[static_cast<std::size_t>(sp)];
    }
    if (rate != 0.0 || root->residual_id < 0)
        return rate;
    const double dt =
        std::max(root_tol_ > 0.0 ? root_tol_ : 0.0, 1e-12 * std::max(1.0, std::fabs(t_)));
    std::vector<double> xp(x_, x_ + m_.ns);
    for (std::size_t si = 0; si < xp.size(); ++si)
        xp[si] += dt * f[si];
    m_.at(t_ + dt, xp.data());
    const double past = m_.eval.evaluate(root->residual_id);
    m_.at(t_, x_);
    return past;
}

void CrossingSides::begin_read(EventModel &model, const EventResiduals &residuals, double t,
                               const double *x) {
    const double before = std::exchange(last_read_at_, t);
    const bool again = t == std::nextafter(before, std::numeric_limits<double>::infinity());
    for (std::size_t ui = 0; ui < side_.size(); ++ui) {
        if (side_[ui] != 0 && again) {
            const int ei = static_cast<int>(ui);
            model.at(before, x);
            const bool unmoved = residuals.of(ei) == residual_[ui];
            model.at(t, x);
            residual_[ui] = residuals.of(ei);
            if (unmoved)
                continue;
        }
        side_[ui] = 0;
    }
}

void CrossingSides::let_go_if_moved(int ei, EventResiduals &residuals, bool written) {
    const auto ui = static_cast<std::size_t>(ei);
    if (side_[ui] == 0)
        return;
    bool stays = residuals.of(ei) == residual_[ui];
    if (stays && written) {
        residuals.forget_flows();
        stays = residuals.drift(ei) * side_[ui] > 0.0;
    }
    if (!stays)
        side_[ui] = 0;
}

} // namespace bngsim::held
