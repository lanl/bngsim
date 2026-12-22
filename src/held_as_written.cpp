// The switches of a held run as a row, or the events of an instant, read them. See
// held_as_written.hpp.

#include "held_as_written.hpp"

#include "held_settle.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <vector>

namespace bngsim::held {

void AsWritten::took(const HeldInstant *in) {
    if (in == nullptr)
        return;
    flips_ = in->row_flips;
    t_ = in->t;
}

void AsWritten::replanned(double t, const HeldRescheduleResult &rr) {
    if (t_ != t) {
        flips_.clear();
        t_ = t;
    }
    const std::vector<HeldFlip> &moved = rr.immediate_flips;
    flips_.erase(std::remove_if(flips_.begin(), flips_.end(),
                                [&](const HeldFlip &fl) {
                                    return std::any_of(
                                        moved.begin(), moved.end(),
                                        [&](const HeldFlip &m) { return m.slot == fl.slot; });
                                }),
                 flips_.end());
    flips_.insert(flips_.end(), rr.row_flips.begin(), rr.row_flips.end());
}

void AsWritten::rooted_at(double t, const double *x) {
    rooted_.clear();
    host_.eval_roots(t, x, u_);
    for (int r = 0; r < host_.n_roots(); ++r) {
        const HeldRoot &root = plan_.roots[static_cast<std::size_t>(r)];
        const double u = u_[static_cast<std::size_t>(r)];
        for (std::size_t j = 0; j < root.slots.size(); ++j) {
            const HeldRootSlot &sl = root.slots[j];
            const double scale = host_.eval_roundn_scale(r, static_cast<int>(j), t, x);
            const double want = slot_value_at(sl, u, scale);
            const double cur = host_.branch(sl.slot);
            if (!(want == cur || (std::isnan(want) && std::isnan(cur))))
                rooted_.push_back(HeldFlip{sl.slot, want, sl.in_rhs, {}, {}});
        }
    }
}

bool AsWritten::set(double t, const double *x) {
    if (t_ != t)
        return false;
    const int n_rooted = host_.n_roots();
    const bool flips = !flips_.empty();
    if (!flips) {
        if (n_rooted == 0)
            return false;
        rooted_at(t, x);
        if (rooted_.empty())
            return false;
    }
    back_.clear();
    const auto keep = [&](int slot, bool in_rhs) {
        back_.push_back(HeldFlip{slot, host_.branch(slot), in_rhs, {}, {}});
    };
    for (const HeldFlip &fl : flips_)
        keep(fl.slot, fl.in_rhs);
    for (const HeldDependent &dep : plan_.dependents)
        keep(dep.slot, dep.in_rhs);
    for (int r = 0; r < n_rooted; ++r)
        for (const HeldRootSlot &sl : plan_.roots[static_cast<std::size_t>(r)].slots)
            keep(sl.slot, sl.in_rhs);
    host_.row_branches(flips ? flips_ : rooted_);
    const std::size_t passes = plan_.dependents.size() + static_cast<std::size_t>(n_rooted) + 1;
    for (std::size_t pass = 0; pass < passes; ++pass) {
        bool dep_rhs = false;
        bool changed = host_.update_dependents(t, x, dep_rhs);
        rooted_at(t, x);
        if (!rooted_.empty()) {
            host_.row_branches(rooted_);
            changed = true;
        }
        if (!changed)
            break;
    }
    integ_.parameters_changed();
    return true;
}

void AsWritten::set_back() {
    host_.row_branches(back_);
    integ_.parameters_changed();
}

void AsWritten::row(int i, double t) {
    const double *x = integ_.state();
    const bool is_set = set(t, x);
    host_.row(i, t, x, integ_.sensitivities());
    if (is_set)
        set_back();
}

bool AsWritten::fire(double t, const std::vector<HeldEventStop> &stops,
                     const std::vector<RootHit> &hits, const std::vector<int> &seeds,
                     double root_tol, bool on_crossing, const std::function<void(int)> &after_fire,
                     std::vector<int> &fired, std::vector<HeldEventFireInfo> *records) {
    bool is_set = set(t, integ_.state());
    bool was_set = is_set;
    const std::function<void(int)> hook = [&](int ei) {
        if (is_set)
            set_back();
        if (after_fire)
            after_fire(ei);
        is_set = set(t, integ_.state());
        was_set = was_set || is_set;
    };
    const bool any = host_.fire_events(t, integ_.state(), stops, hits, seeds, root_tol, on_crossing,
                                       hook, fired, records);
    if (is_set)
        set_back();
    read_again_at_ = was_set ? std::nextafter(t, std::numeric_limits<double>::infinity())
                             : std::numeric_limits<double>::infinity();
    return any;
}

bool AsWritten::at_start(double t, const std::function<bool()> &read) {
    if (plan_.start_row_flips.empty() || !set(t, integ_.state()))
        return read();
    const bool any = read();
    set_back();
    read_again_at_ = std::nextafter(t, std::numeric_limits<double>::infinity());
    return any;
}

} // namespace bngsim::held
