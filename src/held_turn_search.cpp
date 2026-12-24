// When a trigger turns, and how that moves with a parameter. See held_turn_search.hpp.

#include "held_turn_search.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace bngsim::held {

namespace {

// How far apart the two one-sided differences of a turn may be, of the larger.
constexpr double kTurnSmoothTol = 1e-3;

} // namespace

TurnSearch::TurnSearch(double t, double reach)
    : first_(4.0 * std::numeric_limits<double>::epsilon() * std::max(std::fabs(t), 1.0)),
      reach_(reach) {}

std::optional<double> TurnSearch::find(const Holds &holds, double by, double about) const {
    for (double w = first_;; w = std::min(4.0 * w, reach_)) {
        double before = about - w;
        double after = about + w;
        const bool was = holds(by, before);
        if (holds(by, after) != was) {
            const double narrow = std::numeric_limits<double>::epsilon() * first_;
            for (double mid = before + 0.5 * (after - before);
                 after - before > narrow && before < mid && mid < after;
                 mid = before + 0.5 * (after - before))
                (holds(by, mid) == was ? before : after) = mid;
            return before + 0.5 * (after - before);
        }
        if (w >= reach_)
            return std::nullopt;
    }
}

std::optional<double> TurnSearch::speed(const Holds &holds, double away, double longest,
                                        double shortest, double grain) const {
    // A shift of a few roundings of the clock is none, nor is one of what the trigger reads.
    // Less than one of 1e9 cells that hardly grow leaves them where they are, and the two
    // differences then agree on a time that only the other species moves.
    const double rounding = 4.0 * std::max(first_, grain);
    // Whether the two differences were apart by more than rounding can make them.
    bool apart = false;
    for (double by = longest; by >= shortest; by *= 0.1) {
        const std::optional<double> up = find(holds, by, away);
        const std::optional<double> down = up.has_value() ? find(holds, -by, away) : std::nullopt;
        if (!down.has_value())
            continue;
        const double later = *up - away;
        const double earlier = away - *down;
        const double shift = std::max(std::fabs(later), std::fabs(earlier));
        if (std::fabs(later - earlier) > kTurnSmoothTol * shift + 4.0 * grain) {
            if (shift <= rounding && apart)
                return std::nullopt;
            apart = apart || kTurnSmoothTol * shift > rounding;
            if (shift > rounding)
                continue;
        }
        // A trigger that turns again and again, at every second whole X, is found at another
        // of its turns once the move takes it past one, and after a whole number of them the
        // two differences agree. A shorter move then puts the turn somewhere else.
        const std::optional<double> check = find(holds, kTurnCheckFraction * by, away);
        if (check.has_value() && std::fabs((*check - away) - kTurnCheckFraction * later) <=
                                     10.0 * kTurnSmoothTol * shift + rounding)
            return (*up - *down) / (2.0 * by);
    }
    return std::nullopt;
}

} // namespace bngsim::held
