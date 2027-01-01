// The guard of a held run against crossings that never end. See held_guard.hpp.

#include "held_guard.hpp"

#include "bngsim/types.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace bngsim::held {

void CrossingGuard::stopped_at(double t, const std::vector<RootHit> &hits) {
    const auto counts = [](const RootHit &hit) {
        return hit.surface >= 0 && !hit.grazing_near_miss;
    };
    for (auto here = hits.begin(); here != hits.end(); ++here) {
        const RootHit &hit = *here;
        // The two bounds of one cell are one crossing. Two that the run stands on one after the
        // other are two, also where no double of the run lies between them.
        if (!counts(hit) || std::any_of(hits.begin(), here, [&](const RootHit &one) {
                return counts(one) && one.surface == hit.surface;
            }))
            continue;
        Crossings &c = of_[static_cast<std::size_t>(hit.surface)];
        const double gap = t - c.t;
        if (++c.count > 1) {
            c.shrinks_by = gap / c.gap; // 0 at the second, whose gap is the first
            c.shrinking = c.count > 2 && c.shrinks_by <= kHeldClosingRatio ? c.shrinking + 1 : 0;
            const bool close = too_close(hit.surface, t, gap);
            c.widest = close ? std::max(c.close > 0 ? c.widest : 0.0, gap) : 0.0;
            c.close = close ? c.close + 1 : 0;
            c.gap = gap;
        }
        c.t = t;
        if (c.close < kHeldChatterCrossings)
            continue;
        integ_.refuse_unresolved_start(); // the columns hold the run where it is (#2377)
        std::ostringstream why;
        why << "the last " << c.close << " each within " << std::setprecision(3) << c.widest
            << " of the one before, closer together than the run can tell apart";
        refuse(hit.surface, t, why.str());
    }
}

// Whether two crossings of surface `r`, the later one at `t`, lie closer together than a part of
// the run no run could be made of, or the state went no further from the surface between them than
// its tolerance: which side it is on is then set by the run's error. The second asks where a rate
// reads a jump there, as nothing else turns on the side, and only where that many gaps as short
// fit in the run.
bool CrossingGuard::too_close(int r, double t, double gap) const {
    if (gap < kHeldChatterSpan * t_span_)
        return true;
    const HeldRoot &root = plan_.roots[static_cast<std::size_t>(r)];
    const bool read = std::any_of(root.slots.begin(), root.slots.end(),
                                  [](const HeldRootSlot &sl) { return sl.in_rhs; });
    if (!root.reads_state || !root.has_jump || !read || !(gap * kHeldChatterCrossings < t_span_))
        return false;
    const double *x = integ_.state();
    std::vector<int> species;
    std::vector<double> gx;
    double speed = 0.0;
    host_.eval_root_grad(r, t, x, species, gx, speed);
    std::vector<double> f(static_cast<std::size_t>(integ_.size()));
    integ_.flows(t, x, f.data());
    for (std::size_t k = 0; k < species.size(); ++k)
        speed += gx[k] * f[static_cast<std::size_t>(species[k])];
    return stayed_within(host_.root_tolerance(r, x, species, gx), speed, gap);
}

void CrossingGuard::refuse_if_closing_in(double t) const {
    for (std::size_t r = 0; r < of_.size(); ++r) {
        const Crossings &c = of_[r];
        if (c.shrinking < kHeldClosingGaps || !(t - c.t <= c.gap))
            continue;
        std::ostringstream why;
        why << std::setprecision(6) << "each of the last " << c.shrinking
            << " gaps between them at most " << kHeldClosingRatio
            << " of the one before, so they close in on about t = "
            << c.t + c.gap * c.shrinks_by / (1.0 - c.shrinks_by);
        refuse(static_cast<int>(r), t, why.str());
    }
}

void CrossingGuard::refuse(int r, double t, const std::string &why) const {
    const long count = of_[static_cast<std::size_t>(r)].count;
    const int slot = plan_.roots[static_cast<std::size_t>(r)].slots.front().slot;
    std::ostringstream msg;
    msg << std::setprecision(17) << "By t = " << t
        << " the run has crossed the surface of branch slot " << slot << " " << count << " times, "
        << why
        << ". The switch chatters, or infinitely many of its crossings come before some instant, "
           "and no run gets past that by taking them one by one. bngsim refuses rather than pick "
           "a side.";
    throw Chattering(msg.str(), slot, t, count);
}

} // namespace bngsim::held
