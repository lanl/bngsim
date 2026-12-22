// The derivative of the value an event assigns, by differences: the checks on one (issues
// #767 and #915), which both engines make. Described in src/value_difference.cpp.

#pragma once

#include <functional>

namespace bngsim {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// Takes the central difference `d` over the step `h` again over wider steps, where it keeps
// too few digits: `rounding` is what it can be off by, and is updated with it.
void widen_difference(const std::function<double(double)> &value_at, double h, double value_here,
                      double value_size, double &d, double &rounding);

// Whether the value is smooth across the step `h`, so that its difference is a derivative.
// `lo`, `here` and `hi` are the value at -h, 0 and +h; `reach` is the largest of the value and
// of everything it reads; `moved` is the size of what the step moves.
bool smooth_across(const std::function<double(double)> &value_at, double h, double lo, double here,
                   double hi, double reach, double moved);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim
