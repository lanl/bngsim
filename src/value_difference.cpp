// The derivative of the value an event assigns, by differences: the checks on one (issues
// #767 and #915), which both engines make.

#include "value_difference.hpp"

#include "cvode_impl.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

namespace bngsim {

// A central difference of an assigned value that keeps too few digits is
// taken again over wider steps. A value far larger than the state it reads
// leaves little of the narrow step in the difference: `X + D` with D = 100
// moves by 2e-15 at X = 1e-9, under one ulp of 100, and ∂c/∂X came back 0
// for 1; at X = 1e-3 it was off by 1e-5.
//
// The steps climb from the narrow one by factors of a hundred, to a
// millionth of the value. A step passes where
//   - the value is straight across it, the two halves of the difference
//     agreeing to rounding;
//   - the difference over half the step is the same, to that one's
//     rounding, which a term odd about the point, X·|X| or X³, is not;
//   - it agrees with the step before it, to that one's rounding.
// The climb ends at the first step that fails, and the difference kept is
// the last one the step after it agreed with, or the widest of all. A step
// that only just resolves a term cannot tell a slope from a curve: at the
// first step where `D + X·|X|/2` with D = 1e9 shows at all it reads 5e-4,
// within its own rounding, and the next reads 0.05.
//
// `D + max(0, X − K)` bends inside a step wider than K, and `D + floor(X)`
// jumps inside one wider than the distance to the next integer. Taken from
// the widest step down, a staircase is straight and agrees with a narrow
// difference that kept no digits at all: `D + floor(X)` with D = 1e9 came
// back 1 for 0.
//
// Climbed from below, a staircase is still straight where its tread lies
// on the ladder: `D + K·floor(X/K + 0.5)` with K = 1e-5 is flat at every
// step under K, where it reads 0 and agrees with anything, and is its
// slope at every step from K up. So the difference kept is asked once more
// at the finest steps it can show at, a few ulp of the value: a line shows
// there, and a tread wider than that does not. Where it does not show, the
// narrow difference stands. A staircase finer than about 16 ulp of the
// value is its slope as far as the value can be read.
//
// `value_at(offset)` evaluates the value with the variable moved by the
// offset, and leaves the evaluator there.
void widen_difference(const std::function<double(double)> &value_at, double h, double value_here,
                      double value_size, double &d, double &rounding) {
    if (!std::isfinite(d) || !(rounding > kAssignedDerivativeRelTol * std::fabs(d))) {
        return;
    }
    const double eps = std::numeric_limits<double>::epsilon();
    const double narrow = d;
    const double narrow_rounding = rounding;
    std::vector<double> steps;
    for (double wide = 1e-6 * value_size; wide > 4.0 * h; wide *= 1e-2) {
        steps.push_back(wide);
    }
    // The last step to pass, which the next has still to agree with.
    double last = d;
    double last_rounding = rounding;
    double last_width = h;
    double width = h; // of the difference kept
    bool climbed = true;
    for (auto step = steps.rbegin(); step != steps.rend(); ++step) {
        const double wide = *step;
        const double w_hi = value_at(wide);
        const double w_lo = value_at(-wide);
        const double h_hi = value_at(0.5 * wide);
        const double h_lo = value_at(-0.5 * wide);
        const double d_wide = (w_hi - w_lo) / (2.0 * wide);
        const double d_half = (h_hi - h_lo) / wide;
        const double bend = (w_hi - value_here) - (value_here - w_lo);
        const double half_rounding = 4.0 * eps * value_size / wide;
        if (!(std::isfinite(d_wide) && std::fabs(bend) <= 16.0 * eps * value_size &&
              std::fabs(d_wide - d_half) <= half_rounding + 1e-9 * std::fabs(d_wide) &&
              std::fabs(d_wide - last) <= last_rounding + 1e-9 * std::fabs(d_wide))) {
            climbed = false;
            break;
        }
        d = last;
        rounding = last_rounding;
        width = last_width;
        last = d_wide;
        last_rounding = 2.0 * eps * value_size / wide;
        last_width = wide;
    }
    if (climbed) {
        d = last;
        rounding = last_rounding;
        width = last_width;
    }
    if (d == narrow || d == 0.0) {
        return;
    }
    // The slope kept, at the finest steps it can show at.
    const double unit = eps * value_size;
    const double fine = 4.0 * unit / std::fabs(d);
    for (int k = 1; k <= 4 && 4.0 * fine < width; ++k) {
        const double seen = value_at(k * fine) - value_at(-k * fine);
        if (!(std::fabs(seen - 2.0 * k * fine * d) <= 8.0 * unit)) {
            d = narrow;
            rounding = narrow_rounding;
            return;
        }
    }
}

// A central difference says nothing where the value steps or bends inside
// it (issue #915). `u := piecewise(5, time >= T0 + 1, 0)` assigned by an
// event at `time >= T0 + 1` steps in the time and in T0 at the instant it
// is read: ∂h/∂T0 and ∂h/∂t·∂t*/∂T0 were each 5 over the width of a
// difference, and dB/dT0 came back −3.3e6 for 0 at T0 = 0.5. A bend,
// `max(time − 2.3, 0)` read at 2.3, came back as the mean of its two slopes.
//
// Across a smooth value the difference over half the step is half as
// large, and the second difference about the point a quarter as large. A
// step inside the difference doubles the first or loses it, a value that
// turns inside it changes it, and a bend at the point leaves the first
// alone and halves the second. `lo` and `hi` are the value at −h and +h,
// and `value_at(offset)` reads it anywhere between. False where either is
// off by more than a part in 1e3 of what the value moves by across the
// step.
//
// The readings round, too, and by more than their own last digits where
// the value is a difference of larger things: `(D + q·time) − D` with D at
// 1e6 rounds by an ulp of 1e6. What is out by no more than 16 ulp of
// `reach`, the largest of the value and of everything it reads, may be
// that rounding. It is let pass up to 2e-9 of the value's size, which
// leaves the derivative in doubt by a few parts in 1e3 of the value per
// unit relative change of what is moved: a saturated `X³/(8 + X³)` at
// X = 2000 is inside that, and a term with a coefficient of 1e-9. Where
// it leaves more in doubt, `(X + Y) − Y` with Y at 1e9, the difference is
// not a derivative to those parts in 1e3, and the run is refused as it is
// for a step.
bool smooth_across(const std::function<double(double)> &value_at, double h, double lo, double here,
                   double hi, double reach, double moved) {
    const double span = std::fabs(hi - here) + std::fabs(here - lo);
    // A value that is not finite at the point or beside it has no
    // derivative there: `1/(X − 3)` read at X = 3 came back as 1.1e11.
    if (!std::isfinite(span)) {
        return false;
    }
    // A value that reads the same at −h, at the point and at +h either
    // does not read what is moved, or the step is a whole number of its
    // periods: `(X + 0.25) − floor(X + 0.25)` with X at 1e6 has a step of
    // exactly one period, reads 0.25 at all three, and its difference is 0
    // for a derivative of 1. It is asked between them, off any simple
    // fraction of the step: at half of it a period of half the step reads
    // the same again.
    if (span == 0.0) {
        const double off = 0.6180339887498949 * h;
        const double may = std::max(
            std::min(16.0 * std::numeric_limits<double>::epsilon() * reach,
                     2.0 * kAssignedDifferenceStep * kAssignedSmoothRelTol * std::fabs(here)),
            std::numeric_limits<double>::min());
        return std::fabs(value_at(off) - here) <= may && std::fabs(value_at(-off) - here) <= may;
    }
    const double half_hi = value_at(0.5 * h);
    const double half_lo = value_at(-0.5 * h);
    const double whole = (hi - here) - (here - lo);
    const double half = (half_hi - here) - (here - half_lo);
    const double size = std::max({std::fabs(lo), std::fabs(here), std::fabs(hi)});
    const double rounding = std::min(16.0 * std::numeric_limits<double>::epsilon() * reach,
                                     2.0 * kAssignedDifferenceStep * kAssignedSmoothRelTol * size);
    // The smallest normal number stands in for the rounding of a value
    // that is itself denormal.
    const double allowed =
        std::max({kAssignedSmoothRelTol * span, rounding, std::numeric_limits<double>::min()});
    if (std::fabs((hi - lo) - 2.0 * (half_hi - half_lo)) <= allowed &&
        std::fabs(half - 0.25 * whole) <= allowed) {
        return true;
    }
    // A value that is flat at the point. `X³/(8 + X³)` with X at 0 is
    // that, and `(X − Y)³` where X is Y: the derivative there is 0, and
    // the difference gives 1e-19. The two tests above take it for a value
    // that turns inside the step, because the difference over half the
    // step is a quarter or less of the one over the whole. Two kinds pass.
    const double up = hi - here;
    const double down = lo - here;
    const double half_up = half_hi - here;
    const double half_down = half_lo - here;
    // A side leaves the point as a power of order 1.75 or more where what
    // it has moved by at half the step is 0.3 or less of the whole. A side
    // that has not moved at the whole step must not have moved at half.
    auto as_a_power = [](double whole_side, double half_side) {
        if (whole_side == 0.0) {
            return half_side == 0.0;
        }
        const double ratio = half_side / whole_side;
        return ratio > 1.0 / 4096.0 && ratio <= 0.3;
    };
    // One that is even about the point and leaves it as such a power:
    // `X⁴/(K⁴ + X⁴)` at 0, `((X − 3)/1e-3)⁴` at 3. An even value has
    // derivative 0 at the point where it has one, and the central
    // difference of an even value is 0 whatever its size. `abs(X − 3)` is
    // even too, has none, and halves over half the step. (A kink under an
    // even term steep enough to hide it, `abs(X − 3) + 1e13·abs(X − 3)³`,
    // passes: its two slopes are under 1% of the slope a step away.)
    const double even = std::max(rounding, std::numeric_limits<double>::min());
    if (up != 0.0 && std::fabs(up - down) <= even && std::fabs(half_up - half_down) <= even &&
        as_a_power(up, half_up)) {
        return true;
    }
    // And one that leaves the point as such a power on each side it moves
    // on, and does not move to speak of: its slope across the step, times
    // what is moved (or 1, if that is larger), is under a millionth of the
    // value (or of 1, if the value is larger than that, or is smaller than
    // what it moves by across the step: `(time − 0.3)³` read at 0.2 + 0.1
    // is 1.7e-49 there, not 0). Then the difference across it is no slope,
    // relative or absolute.
    //
    // Both are asked. The shape alone is not enough:
    // `5·min(max((q − 1)/1e-6, 0), 1)²` at q = 1 leaves the point as a
    // square and is done inside the step, a Hill function of X at 0 with a
    // half-saturation of 1e-8 is past it in ten steps, and
    // `1e6·max(X − 1, 0)^1.81` has a slope of 25 one step on: the
    // difference gave 2.5e6, 1e6 and 6.9 for a derivative of 0. Nor is the
    // value's own size a scale to measure by: beside an offset of 1e9 a
    // bend 0.4 of the step out came back as 300. And the size alone is not
    // enough: a step of 1e-18 at the fire instant, in a model whose values
    // are that small, is the step this was written for.
    const double moves = std::max(std::fabs(up), std::fabs(down));
    const double scale = std::fabs(here) <= moves ? 1.0 : std::min(std::fabs(here), 1.0);
    const double cap = kAssignedFlatSlope * scale * h / std::max(moved, 1.0);
    return as_a_power(up, half_up) && as_a_power(down, half_down) && moves <= cap;
}

} // namespace bngsim
