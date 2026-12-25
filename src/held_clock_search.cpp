// The first crossing of a function of the time alone. See held_clock_search.hpp.

#include "held_clock_search.hpp"

#include "held_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace bngsim::held {

namespace {

// A number in [0, 1) with no pattern in `p` (the finalizer of SplitMix64), and the same in every
// run.
double scatter(std::uint64_t p) {
    p *= 0x9e3779b97f4a7c15ULL;
    p = (p ^ (p >> 30)) * 0xbf58476d1ce4e5b9ULL;
    p = (p ^ (p >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<double>((p ^ (p >> 31)) >> 11) * 0x1p-53;
}

} // namespace

// Each place is up to 0.3 of the spacing off an even one.
std::vector<double> clock_places(double a, double b, std::size_t n) {
    std::vector<double> t(n + 1);
    for (std::size_t p = 1; p < n; ++p)
        t[p] = a + (b - a) * ((static_cast<double>(p) + 0.6 * (scatter(p) - 0.5)) /
                              static_cast<double>(n));
    t.front() = a;
    t.back() = b;
    return t;
}

ClockSearch::ClockSearch(std::function<double(double)> value, std::function<bool(double)> off,
                         double narrowest)
    : value_(std::move(value)), off_(std::move(off)), narrowest_(narrowest) {}

// Seen from afar, several crossings can be one: a function that goes through zero with a ripple on
// it, small beside how far it goes from one place to the next. So the time just before a crossing
// is looked at from nearer and nearer.
std::optional<ClockSearch::Crossing> ClockSearch::first(const std::vector<double> &t,
                                                        const std::vector<double> &g) {
    readings_ = 0;
    std::optional<Part> found = first_between(t, g);
    if (!found)
        return std::nullopt;
    double back = 2.0 * (found->hi - found->lo);
    close_in(*found);
    for (; back > narrowest_; back /= static_cast<double>(kHeldClockParts)) {
        const double lo = std::max(t.front(), found->hi - back);
        const double g_lo = lo > t.front() ? value_(lo) : g.front();
        std::optional<Part> earlier = Part{t.front(), g.front(), lo, g_lo};
        if (!off_(g_lo))
            earlier = first_in({lo, g_lo, found->hi, found->g_hi});
        if (!earlier || !(earlier->hi < found->hi))
            continue;
        close_in(*earlier);
        found = earlier;
    }
    return Crossing{found->hi, found->g_hi};
}

// Narrows a part with a crossing in it to two doubles side by side (contract D11).
void ClockSearch::close_in(Part &crossing) {
    while (true) {
        const double mid = crossing.lo + 0.5 * (crossing.hi - crossing.lo);
        if (!(mid > crossing.lo && mid < crossing.hi))
            return;
        const double g = value_(mid);
        if (off_(g)) {
            crossing.hi = mid;
            crossing.g_hi = g;
        } else {
            crossing.lo = mid;
            crossing.g_lo = g;
        }
    }
}

std::optional<ClockSearch::Part> ClockSearch::first_in(const Part &whole) {
    if (!(whole.hi - whole.lo > narrowest_))
        return off_(whole.g_hi) ? std::optional<Part>(whole) : std::nullopt;
    const std::vector<double> t = clock_places(whole.lo, whole.hi, kHeldClockParts);
    std::vector<double> g(t.size());
    std::transform(t.begin() + 1, t.end() - 1, g.begin() + 1, value_);
    g.front() = whole.g_lo;
    g.back() = whole.g_hi;
    readings_ += kHeldClockParts - 1;
    return first_between(t, g);
}

std::optional<ClockSearch::Part> ClockSearch::first_between(const std::vector<double> &t,
                                                            const std::vector<double> &g) {
    const std::size_t n = t.size() - 1;
    std::vector<double> bends(n + 1, 0.0); // half its second derivative, at each place
    for (std::size_t p = 1; p < n; ++p) {
        const double before = t[p] - t[p - 1];
        const double after = t[p + 1] - t[p];
        const double line = (g[p - 1] * after + g[p + 1] * before) / (before + after);
        bends[p] = std::fabs(g[p] - line) / (before * after);
    }
    for (std::size_t p = 0; p < n; ++p) {
        const Part part{t[p], g[p], t[p + 1], g[p + 1]};
        double bend = 0.0; // the most at the kHeldClockParts places about it
        for (std::size_t q = p + 1 - std::min(p, kHeldClockParts / 2);
             q < std::min(n, p + 1 + kHeldClockParts / 2); ++q)
            bend = std::max(bend, bends[q]);
        if (may_hide_one(part, bend)) {
            if (const auto found = first_in(part))
                return found;
        } else if (off_(part.g_hi)) {
            return part;
        }
    }
    return std::nullopt;
}

// Whether the function may cross in `part` and cross back. A smooth one that reads g1 and g2 at
// the ends of a part `w` wide is off the line between them by at most bend·w²·s·(1 − s), s of the
// way across. It gets to zero and back only where that is more than the line's height somewhere:
// where bend·w² > (√g1 + √g2)². With g1 and g2 on either side of zero it crosses once.
bool ClockSearch::may_hide_one(const Part &part, double bend) const {
    const double w = part.hi - part.lo;
    if (!(w > narrowest_) || readings_ >= kHeldClockMostReadings)
        return false;
    const double ends = std::sqrt(std::fabs(part.g_lo)) + std::sqrt(std::fabs(part.g_hi));
    const double room = off_(part.g_hi) ? std::fabs(part.g_hi - part.g_lo) : ends * ends;
    return kHeldClockMargin * bend * w * w > room;
}

} // namespace bngsim::held
