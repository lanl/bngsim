// Whether the order of two crossings close together changes a held run's columns
// (docs/development/integrator-contract.md, D12 and D15).

#pragma once

#include "bngsim/held.hpp"
#include "crossing_record.hpp"
#include "held_engine.hpp"
#include "integrator.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// Switches that flip together: each with its value before and after, in one order, and the
// surfaces the state crossed (none for a scheduled instant).
struct Flips {
    std::vector<HeldFlip> before;
    std::vector<HeldFlip> after;
    std::vector<int> surfaces;

    bool empty() const { return after.empty(); }
    void add(HeldFlip fl, double value_before) {
        before.push_back(fl);
        before.back().value = value_before;
        after.push_back(std::move(fl));
    }
};

// The slots of `flips` that the rates read.
inline std::vector<int> slots_of(const Flips &flips) {
    std::vector<int> out;
    for (const HeldFlip &fl : flips.after)
        if (fl.in_rhs && std::find(out.begin(), out.end(), fl.slot) == out.end())
            out.push_back(fl.slot);
    return out;
}

// Switches that flipped at an instant already applied. A crossing found within `band` after it
// may have come before it under another parameter value (D15).
struct RecentFlips {
    double t = 0.0;
    double band = 0.0;
    Flips flips;
};

// The events that fired at an instant, with the state on either side of them.
struct RecentEvents {
    double t = 0.0;
    double band = 0.0;
    std::vector<double> x_before;
    std::vector<double> x_after;
    std::vector<double> tau; // length nc
    std::vector<HeldEventFireInfo> records;
    std::vector<char> held; // each event's trigger, before them
};

// How many instants of a kind a run remembers: one near tie may hide behind the next.
inline constexpr std::size_t kRecentInstants = 8;

template <class Instant> void remember_instant(std::vector<Instant> &recent, Instant instant) {
    if (recent.size() == kRecentInstants)
        recent.erase(recent.begin());
    recent.push_back(std::move(instant));
}

inline bool contains(const std::vector<int> &v, int j) {
    return std::find(v.begin(), v.end(), j) != v.end();
}

inline void add_unique(std::vector<int> &v, int j) {
    if (!contains(v, j))
        v.push_back(j);
}

// The τ of flip `fl` in column `j`: 0 where the plan gives none.
double tau_of(const HeldFlip &fl, int j);

// How fast flip `fl`'s crossing moves in column `j`, bends too: 0 where the
// plan gives none.
double moves_of(const HeldFlip &fl, int j);

// τ of `fl` in column `j`, or where that is 0 how fast its crossing moves: of a jump or a bend.
double rate_of(const HeldFlip &fl, int j);

// Whether two τ values agree to within rounding.
bool taus_agree(double a, double b);

// Members whose crossings move alike in one column, by their index.
struct RateGroup {
    double tau = 0.0;
    std::vector<std::size_t> members;
};
std::vector<RateGroup> grouped(const std::vector<std::size_t> &members,
                               const std::function<double(std::size_t)> &rate);

// Whether two orders of the same changes took a species from `before` to one value.
bool orders_agree(double a, double b, double before);

// Whether two finite values agree to within rounding, or to `rel_tol` of the larger.
bool same_to_rounding(double a, double b, double rel_tol);

// The right-hand side on each side of two changes, a and b: `f10` with a made and b not.
struct CornerFlows {
    std::vector<double> f00;
    std::vector<double> f10;
    std::vector<double> f01;
    std::vector<double> f11;

    // Whether each change does the same with the other made as without.
    bool commute() const;
};

// Whether two flows are the same to within rounding.
bool flows_agree(const std::vector<double> &a, const std::vector<double> &b);

// `flips` at the values their slots hold now.
std::vector<HeldFlip> as_held(const Host &host, const std::vector<HeldFlip> &flips);

// Whether a surface of `surfaces` is approached at another speed by the flow `fb` than `fa`: one
// that differs by more than rounding, and than `rel_tol` of the terms it is summed from.
bool flow_changes_surface(Host &host, double t, const double *x, const std::vector<int> &surfaces,
                          const std::vector<double> &fa, const std::vector<double> &fb,
                          double rel_tol = 0.0);

// Tests whether flipping two disjoint sets of switches commutes in f(t, x) and does not couple
// into each other's surface normal speeds. Adds order-dependent columns to `at_a_tie`.
void check_order(Integrator &integ, Host &host, double t, const double *x, const Flips &cur,
                 const Flips &nbr, std::vector<int> &at_a_tie);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
