// When a trigger turns, and how that moves with a parameter, found by looking: the turn is
// bracketed, the state is moved a little and the turn is bracketed again. For a crossing the
// trigger's own gradient does not show: past `floor(X) >= 3` and `max(X, 3) <= 3` it is 0, and
// `piecewise(X, Y > 1, 0) >= 2` jumps over 2 as Y passes 1.

#pragma once

#include <functional>
#include <optional>

namespace bngsim::held {

class TurnSearch {
  public:
    // `holds(by, dt)`: whether the trigger holds a time `dt` on with what is moved moved by `by`.
    using Holds = std::function<bool(double by, double dt)>;

    // Looks from the time `t`, and no further from it than `reach`.
    TurnSearch(double t, double reach);

    // When the trigger turns, from `t`. Looks outwards from `about`.
    std::optional<double> find(const Holds &holds, double by, double about) const;

    // How the turn at `away` moves with `by`. Tries `longest` first, and shorter ones down to
    // `shortest` where the turn is not found, its two one-sided differences are apart, or a
    // move by a part of that one does not shift it by that part. None where they stay so: at
    // one of two surfaces that cross just there, say.
    std::optional<double> speed(const Holds &holds, double away, double longest,
                                double shortest) const;

  private:
    double first_; // the nearest it looks
    double reach_;
};

} // namespace bngsim::held
