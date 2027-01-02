// The surfaces of a state switch. See held_surfaces.hpp.

#include "held_surfaces.hpp"

#include <cstddef>
#include <limits>

namespace bngsim::held {

namespace {

// BNG's rint(): the whole number nearest `u`, and the one above at a half. Not taken as
// floor(u + 0.5), as the evaluator does: that sum is 1 at the last double below 0.5, so a state
// just under the surface at 0.5 would read the value above it.
double half_up(double u) {
    const double below = std::floor(u);
    return u - below >= 0.5 ? below + 1.0 : below;
}

} // namespace

double slot_value_at(const HeldRootSlot &sl, double u, double roundn_scale) {
    if (std::isnan(u)) {
        switch (sl.surface_kind) {
        case HeldSurfaceKind::Zero:
            if (sl.holds == HeldHolds::Gt || sl.holds == HeldHolds::Ge || sl.holds == HeldHolds::Eq)
                return 0.0;
            if (sl.holds == HeldHolds::Ne)
                return 1.0;
            return u;
        default:
            return u;
        }
    }
    switch (sl.surface_kind) {
    case HeldSurfaceKind::Zero: {
        const double us = static_cast<double>(sl.sign) * u;
        switch (sl.holds) {
        case HeldHolds::Gt:
            return us > 0.0 ? 1.0 : 0.0;
        case HeldHolds::Ge:
            return us >= 0.0 ? 1.0 : 0.0;
        case HeldHolds::Eq:
            return us == 0.0 ? 1.0 : 0.0;
        case HeldHolds::Ne:
            return us != 0.0 ? 1.0 : 0.0;
        case HeldHolds::Sgn:
            return us > 0.0 ? 1.0 : (us < 0.0 ? -1.0 : 0.0);
        }
        return 0.0;
    }
    case HeldSurfaceKind::Floor:
        return std::floor(u);
    case HeldSurfaceKind::Ceil:
        return std::ceil(u);
    case HeldSurfaceKind::Trunc:
        return std::trunc(u);
    case HeldSurfaceKind::HalfIntegers: {
        const double k = sl.is_rint ? half_up(u) : std::round(u);
        return roundn_scale != 1.0 ? k / roundn_scale : k;
    }
    case HeldSurfaceKind::Knots: {
        int count = 0;
        for (const double kv : sl.knots)
            if (u >= kv)
                ++count;
        return static_cast<double>(count);
    }
    }
    return 0.0;
}

bool on_exact_surface(const HeldRoot &root, double u, double &boundary_val) {
    if (!std::isfinite(u))
        return false;
    switch (root.surface_kind) {
    case HeldSurfaceKind::Zero:
        if (u == 0.0) {
            boundary_val = 0.0;
            return true;
        }
        return false;
    case HeldSurfaceKind::Floor:
    case HeldSurfaceKind::Ceil:
        if (u == std::floor(u)) {
            boundary_val = u;
            return true;
        }
        return false;
    case HeldSurfaceKind::Trunc:
        if (u != 0.0 && u == std::trunc(u)) {
            boundary_val = u;
            return true;
        }
        return false;
    case HeldSurfaceKind::HalfIntegers: {
        const double f = std::floor(u);
        if (u - f == 0.5) {
            boundary_val = u;
            return true;
        }
        return false;
    }
    case HeldSurfaceKind::Knots:
        for (double kv : root.knots) {
            if (u == kv) {
                boundary_val = kv;
                return true;
            }
        }
        return false;
    }
    return false;
}

bool nearest_surface(const HeldRoot &root, double u, double &boundary_val) {
    if (!std::isfinite(u))
        return false;
    switch (root.surface_kind) {
    case HeldSurfaceKind::Zero:
        boundary_val = 0.0;
        return true;
    case HeldSurfaceKind::Floor:
    case HeldSurfaceKind::Ceil:
        boundary_val = std::round(u);
        return true;
    case HeldSurfaceKind::Trunc:
        boundary_val = std::round(u);
        return boundary_val != 0.0;
    case HeldSurfaceKind::HalfIntegers:
        boundary_val = std::floor(u) + 0.5;
        return true;
    case HeldSurfaceKind::Knots: {
        double best = std::numeric_limits<double>::infinity();
        for (const double kv : root.knots) {
            if (std::fabs(u - kv) < best) {
                best = std::fabs(u - kv);
                boundary_val = kv;
            }
        }
        return std::isfinite(best);
    }
    }
    return false;
}

void cell_bounds_of(const HeldRoot &root, double slot_val, double roundn_scale, double &lo,
                    double &hi) {
    lo = -std::numeric_limits<double>::infinity();
    hi = std::numeric_limits<double>::infinity();
    if (!std::isfinite(slot_val))
        return;
    switch (root.surface_kind) {
    case HeldSurfaceKind::Zero:
        return;
    case HeldSurfaceKind::Floor:
        lo = slot_val;
        hi = slot_val + 1.0;
        return;
    case HeldSurfaceKind::Ceil:
        lo = slot_val - 1.0;
        hi = slot_val;
        return;
    case HeldSurfaceKind::Trunc:
        if (slot_val == 0.0) {
            lo = -1.0;
            hi = 1.0;
        } else if (slot_val > 0.0) {
            lo = slot_val;
            hi = slot_val + 1.0;
        } else {
            lo = slot_val - 1.0;
            hi = slot_val;
        }
        return;
    case HeldSurfaceKind::HalfIntegers: {
        const double k = std::round(slot_val * roundn_scale);
        lo = k - 0.5;
        hi = k + 0.5;
        return;
    }
    case HeldSurfaceKind::Knots: {
        const int idx = static_cast<int>(std::llround(slot_val));
        const int m = static_cast<int>(root.knots.size());
        if (idx > 0 && idx <= m)
            lo = root.knots[static_cast<std::size_t>(idx - 1)];
        if (idx >= 0 && idx < m)
            hi = root.knots[static_cast<std::size_t>(idx)];
        return;
    }
    }
}

void slot_values_at_boundary(const HeldRootSlot &sl, double c, double roundn_scale, double &v_neg,
                             double &v_zero, double &v_pos) {
    switch (sl.surface_kind) {
    case HeldSurfaceKind::Zero:
        v_neg = slot_value_at(sl, -1.0, 1.0);
        v_zero = slot_value_at(sl, 0.0, 1.0);
        v_pos = slot_value_at(sl, 1.0, 1.0);
        return;
    case HeldSurfaceKind::Floor: {
        const double k = std::round(c);
        v_neg = k - 1.0;
        v_zero = k;
        v_pos = k;
        return;
    }
    case HeldSurfaceKind::Ceil: {
        const double k = std::round(c);
        v_neg = k;
        v_zero = k;
        v_pos = k + 1.0;
        return;
    }
    case HeldSurfaceKind::Trunc: {
        const double k = std::round(c);
        if (k > 0.0) {
            v_neg = k - 1.0;
            v_zero = k;
            v_pos = k;
        } else {
            v_neg = k;
            v_zero = k;
            v_pos = k + 1.0;
        }
        return;
    }
    case HeldSurfaceKind::HalfIntegers: {
        const double k = std::floor(c);
        v_neg = roundn_scale != 1.0 ? k / roundn_scale : k;
        v_pos = roundn_scale != 1.0 ? (k + 1.0) / roundn_scale : (k + 1.0);
        v_zero = slot_value_at(sl, c, roundn_scale);
        return;
    }
    case HeldSurfaceKind::Knots: {
        std::size_t first = sl.knots.size();
        std::size_t last = 0;
        for (std::size_t j = 0; j < sl.knots.size(); ++j) {
            if (sl.knots[j] == c) {
                if (first == sl.knots.size())
                    first = j;
                last = j;
            }
        }
        if (first == sl.knots.size()) {
            v_neg = v_zero = v_pos = slot_value_at(sl, c, 1.0);
            return;
        }
        v_neg = static_cast<double>(first);
        v_pos = static_cast<double>(last + 1);
        v_zero = slot_value_at(sl, c, 1.0);
        return;
    }
    }
}

} // namespace bngsim::held
