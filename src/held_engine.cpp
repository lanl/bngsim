// bngsim/src/held_engine.cpp — the held engine's run loop (issues #2052, #2055)
//
// See held_engine.hpp. What it owes, by the contract's numbers
// (docs/development/integrator-contract.md):
//
// * G1: a branch holds between instants and located crossings. The loop sets a
//   slot only at an instant of its plan or at a located root.
// * G2: a time or clock crossing is a stop hit exactly. The integrator never
//   steps past the next stop, and returns on it at the double the plan gives.
// * G3: a state crossing (or D11 (a) time root) is located by the integrator's
//   root finder or D14's step screen, and the run restarts at (t*, x(t*)) with
//   x⁺ = x⁻ to the bit.
// * G4: the run restarts exactly at (t*, x(t*)), on the new branches, and the
//   restart takes its first step. It restarts at a smooth pulse's stop too,
//   where no branch flips, as today's engine does (#1286).
// * G6, D1 (a): a row asked at t reports the solution at t, and a row exactly
//   on an instant the side after it: the instants at or before a row are
//   applied before the row is recorded.
// * G7: the flips of one instant are one batch.
// * G9, D13, D16: a state on its surface (at the start, at a located crossing,
//   or parked when another switch flips) is classified by G9's rule using
//   crossing::side_on_surface (with flow term scales for balanced one-species
//   flows). Coupled switches located together are classified jointly; more than
//   one valid solution without the written branch holding is refused by name
//   (solver.branch_not_unique, D16). A slide is refused by name until #2057.
// * D2 (a): two instants a double apart are two instants, the second applied
//   with no step, so the solver's refusal of a step that short (CVODES'
//   CV_TOO_CLOSE) never reaches the caller. A row within the solver's roundoff
//   of the start or of a restart is owed the same way (#1646).
// * D8: a right-hand side that is not finite on the branches just set is
//   refused by name, never handed to the solver, the columns' as well as the
//   state's.
// * G5, with the columns: at an instant they jump by crossing::batch_jump,
//   s⁺ = s⁻ + (f⁻ − f⁺)·τ, reading the flows on either side and the plan's τ
//   alone.

#include "held_engine.hpp"

#include "crossing_record.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace bngsim::held {

namespace {

// One place the run stops: an instant of the plan, a smooth-pulse stop, or
// both on one double.
struct Stop {
    double t;
    const HeldInstant *instant;
    bool pulse;
};

std::vector<Stop> stops_of(const HeldPlan &plan, double t_start) {
    std::vector<Stop> out;
    out.reserve(plan.instants.size() + plan.stops.size());
    double last = t_start;
    for (const HeldInstant &in : plan.instants) {
        if (!(in.t > last))
            throw std::invalid_argument(
                "run_held: the plan's instants must be after the start and ascending, got " +
                std::to_string(in.t) + " after " + std::to_string(last));
        out.push_back({in.t, &in, false});
        last = in.t;
    }
    std::vector<double> pulses(plan.stops);
    std::sort(pulses.begin(), pulses.end());
    for (double t : pulses) {
        if (!(t > t_start))
            continue;
        out.push_back({t, nullptr, true});
    }
    // An instant and a pulse stop on one double are one stop: the instant,
    // restarted as a pulse stop is.
    std::stable_sort(out.begin(), out.end(), [](const Stop &a, const Stop &b) {
        return a.t < b.t || (a.t == b.t && a.instant != nullptr && b.instant == nullptr);
    });
    std::vector<Stop> merged;
    merged.reserve(out.size());
    for (const Stop &s : out) {
        if (!merged.empty() && merged.back().t == s.t) {
            merged.back().pulse = merged.back().pulse || s.pulse;
            continue;
        }
        merged.push_back(s);
    }
    return merged;
}

// Whether every value of `v` is finite.
bool all_finite(const std::vector<double> &v) {
    return std::all_of(v.begin(), v.end(), [](double z) { return std::isfinite(z); });
}

// Checks the clocks an instant lists against the model's `n` species.
void check_clocks(const HeldInstant &in, int n) {
    if (in.clocks.size() != in.clock_values.size())
        throw std::invalid_argument("run_held: an instant at t = " + std::to_string(in.t) +
                                    " has " + std::to_string(in.clock_values.size()) +
                                    " clock values for " + std::to_string(in.clocks.size()) +
                                    " clocks");
    for (int i : in.clocks)
        if (i < 0 || i >= n)
            throw std::invalid_argument("run_held: an instant at t = " + std::to_string(in.t) +
                                        " names clock species " + std::to_string(i) +
                                        ", which the model does not have");
}

// Where the flows `f` at instant `in` are not finite on the branches just set:
// moves each clock the instant lists to where the plan has it (contract D7),
// where the run integrated it within one instant of there and not on it, and
// reads the flows again.
void land_clocks(Integrator &integ, const Host &host, const HeldInstant &in, double t,
                 std::vector<double> &f) {
    double *x = integ.state();
    bool moved = false;
    for (std::size_t k = 0; k < in.clocks.size(); ++k) {
        const auto i = static_cast<std::size_t>(in.clocks[k]);
        const double v = in.clock_values[k];
        if (x[i] == v || !std::isfinite(v) || !host.one_instant(x[i], v))
            continue;
        x[i] = v;
        moved = true;
    }
    if (moved)
        integ.flows(t, x, f.data());
}

// The τ of flip `fl` in column `j`: 0 where the plan gives none.
double tau_of(const HeldFlip &fl, int j) {
    return fl.tau.empty() ? 0.0 : fl.tau[static_cast<std::size_t>(j)];
}

// How fast flip `fl`'s crossing moves in column `j`, bends too: 0 where the
// plan gives none.
double moves_of(const HeldFlip &fl, int j) {
    return fl.moves.empty() ? 0.0 : fl.moves[static_cast<std::size_t>(j)];
}

// The columns' jump at one instant (G5, G7 step 6, D12).
class Jump {
  public:
    Jump(Integrator &integ, Host &host, const HeldInstant &in)
        : integ_(integ), host_(host), in_(in), n_(static_cast<std::size_t>(integ.size())),
          nc_(integ.columns()) {}

    bool any() const {
        if (nc_ == 0)
            return false;
        for (const HeldFlip &fl : in_.flips) {
            if (!fl.tau.empty() && fl.tau.size() != static_cast<std::size_t>(nc_))
                throw std::invalid_argument("run_held: a flip at t = " + std::to_string(in_.t) +
                                            " has " + std::to_string(fl.tau.size()) +
                                            " tau entries for " + std::to_string(nc_) + " columns");
            if (!fl.moves.empty() && fl.moves.size() != static_cast<std::size_t>(nc_))
                throw std::invalid_argument("run_held: a flip at t = " + std::to_string(in_.t) +
                                            " has " + std::to_string(fl.moves.size()) +
                                            " moves entries for " + std::to_string(nc_) +
                                            " columns");
            if (!fl.in_rhs)
                continue;
            for (int j = 0; j < nc_; ++j)
                if (jump_tau(fl, j) != 0.0) // NaN too: refused below
                    return true;
        }
        return false;
    }

    void before(double t, const double *x) {
        s_before_.assign(integ_.sensitivities(), integ_.sensitivities() + n_ * nc_);
        f_before_.assign(n_, 0.0);
        integ_.flows(t, x, f_before_.data());
        old_.clear();
        std::vector<HeldFlip> leaves(in_.flips.begin(), in_.flips.end());
        for (std::size_t k = 0; k < leaves.size(); ++k) {
            old_.push_back(host_.branch(leaves[k].slot));
            leaves[k].value = old_.back();
        }
        host_.require_finite_before(t, x, f_before_.data(), leaves);
    }

    std::vector<double> after(double t, const double *x, const std::vector<double> &f_after) {
        std::vector<double> s = s_before_;
        std::vector<int> at_a_tie;
        std::vector<int> no_tau;
        for (int j = 0; j < nc_; ++j) {
            std::map<double, std::vector<std::size_t>> groups;
            bool finite = true;
            bool moved = false;
            for (std::size_t k = 0; k < in_.flips.size(); ++k) {
                const HeldFlip &fl = in_.flips[k];
                if (!fl.in_rhs)
                    continue;
                const double tau = jump_tau(fl, j);
                finite = finite && std::isfinite(tau);
                moved = moved || tau != 0.0;
                if (std::isfinite(tau))
                    groups[tau].push_back(k);
            }
            if (!finite) {
                no_tau.push_back(j);
                continue;
            }
            if (!moved)
                continue;
            const double *sj = s_before_.data() + static_cast<std::size_t>(j) * n_;
            std::vector<double> got;
            if (groups.size() == 1) {
                got = step(sj, f_before_, f_after, groups.begin()->first);
            } else if (!both_orders(t, x, sj, groups, f_after, got)) {
                at_a_tie.push_back(j);
                continue;
            }
            std::copy(got.begin(), got.end(), s.begin() + static_cast<std::ptrdiff_t>(j * n_));
        }
        if (!at_a_tie.empty() || !no_tau.empty())
            host_.refuse_columns(t, at_a_tie, no_tau);
        return s;
    }

  private:
    double jump_tau(const HeldFlip &fl, int j) const {
        const double tau = tau_of(fl, j);
        if (tau != 0.0)
            return tau;
        const double m = moves_of(fl, j);
        return m != 0.0 && std::isfinite(m) && integ_.frame_owns(j, m) ? m : 0.0;
    }

    std::vector<double> step(const double *s, const std::vector<double> &f_a,
                             const std::vector<double> &f_b, double tau) const {
        crossing::Batch b;
        b.n = n_;
        b.np = 1;
        b.s_before.assign(s, s + n_);
        b.f_before = f_a;
        b.f_after = f_b;
        b.tau = {tau};
        return crossing::batch_jump(b);
    }

    bool flows_on(double t, const double *x, const std::vector<std::size_t> &on,
                  std::vector<double> &f) {
        auto hit = partial_.find(on);
        if (hit == partial_.end()) {
            std::vector<HeldFlip> set(in_.flips.begin(), in_.flips.end());
            for (std::size_t k = 0; k < set.size(); ++k)
                set[k].value = old_[k];
            for (std::size_t k : on)
                set[k].value = in_.flips[k].value;
            host_.flip(set);
            integ_.parameters_changed();
            std::vector<double> got(n_, 0.0);
            integ_.flows(t, x, got.data());
            host_.flip(in_.flips);
            integ_.parameters_changed();
            hit = partial_.emplace(on, std::move(got)).first;
        }
        f = hit->second;
        return std::all_of(f.begin(), f.end(), [](double v) { return std::isfinite(v); });
    }

    bool both_orders(double t, const double *x, const double *s,
                     const std::map<double, std::vector<std::size_t>> &groups,
                     const std::vector<double> &f_after, std::vector<double> &got) {
        std::vector<std::pair<double, const std::vector<std::size_t> *>> order;
        for (const auto &[tau, members] : groups)
            order.emplace_back(tau, &members);
        std::vector<double> scale(n_, 0.0);
        std::vector<std::size_t> terms(n_, 0);
        auto count = [&](const std::vector<double> &f, double tau) {
            for (std::size_t i = 0; i < n_; ++i) {
                const double term = std::fabs(f[i] * tau);
                if (term != 0.0) {
                    scale[i] += term;
                    ++terms[i];
                }
            }
        };
        auto compose = [&](bool ascending, std::vector<double> &out) {
            out.assign(s, s + n_);
            std::vector<double> f_prev = f_before_;
            std::vector<std::size_t> on;
            const std::size_t m = order.size();
            for (std::size_t g = 0; g < m; ++g) {
                const auto &[tau, members] = order[ascending ? g : m - 1 - g];
                on.insert(on.end(), members->begin(), members->end());
                std::sort(on.begin(), on.end());
                std::vector<double> f_next;
                if (g + 1 == m) {
                    f_next = f_after;
                } else if (!flows_on(t, x, on, f_next)) {
                    return false;
                }
                count(f_prev, tau);
                count(f_next, tau);
                out = step(out.data(), f_prev, f_next, tau);
                f_prev = std::move(f_next);
            }
            return true;
        };
        std::vector<double> up;
        std::vector<double> down;
        if (!compose(true, up) || !compose(false, down))
            return false;
        for (std::size_t i = 0; i < n_; ++i) {
            crossing::Sum diff;
            diff.value = up[i] - down[i];
            diff.scale = scale[i] + 2.0 * std::fabs(s[i]);
            diff.terms = terms[i] + (s[i] != 0.0 ? 2 : 0);
            if (!crossing::zero_to_within_rounding(diff))
                return false;
        }
        got = std::move(up);
        return true;
    }

    Integrator &integ_;
    Host &host_;
    const HeldInstant &in_;
    std::size_t n_;
    int nc_;
    std::vector<double> s_before_;
    std::vector<double> f_before_;
    std::vector<double> old_;
    std::map<std::vector<std::size_t>, std::vector<double>> partial_;
};

// ── Rooted surfaces and G9 classification (issue #2055) ──────────────────────

// Value a rooted slot holds at an off-surface residual value `u`.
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
        const double k = sl.is_rint ? std::nearbyint(u) : std::round(u);
        return roundn_scale != 1.0 ? k / roundn_scale : k;
    }
    case HeldSurfaceKind::Knots: {
        if (sl.knots.empty())
            return 0.0;
        int count = u > sl.knots[0] ? 1 : 0;
        for (std::size_t j = 1; j < sl.knots.size(); ++j)
            if (u >= sl.knots[j])
                ++count;
        return static_cast<double>(count);
    }
    }
    return 0.0;
}

// Whether residual `u` sits exactly on a surface of `root`, and if so which
// boundary value `boundary_val` it sits on.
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

// Active cell bounds [lo, hi] for a cell-bounded root given its current slot value.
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

// Slot values on the negative side (`u < c`), on the surface (`u == c`), and
// on the positive side (`u > c`) of boundary `c`.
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

// Computes sparse g_x · f + g_t using crossing::dot_plus_scaled.
crossing::Sum sparse_gdot(const std::vector<int> &sp, const std::vector<double> &gx, double gt,
                          const std::vector<double> &f, const std::vector<double> &f_scale,
                          const std::vector<std::size_t> &f_terms) {
    const std::size_t m = sp.size();
    std::vector<double> fv(m), fs(m);
    std::vector<std::size_t> ft(m);
    for (std::size_t i = 0; i < m; ++i) {
        const auto s = static_cast<std::size_t>(sp[i]);
        fv[i] = f[s];
        fs[i] = f_scale[s];
        ft[i] = f_terms[s];
    }
    return crossing::dot_plus_scaled(gx.data(), fv.data(), fs.data(), ft.data(), m, gt);
}

// Evaluates flows (with scale) on the current branches at (t, x). When the
// state sits exactly on surface `g == 0` with nonzero gradient `sp/gx`, checks
// for a removable/one-sided jump on side `side` (+1 or -1) such as
// `atan(1/X)` at `X = 0` on `X < 0` (PR #2302 review, #2055): if f at `x`
// disagrees with the converging limit along `side * gx / |gx|^2` (or is
// non-finite while the limit converges cleanly), replaces those entries with
// the one-sided limit and sets `used_limit = true`.
void flows_on_side(Integrator &integ, double t, const double *x, int n, const std::vector<int> &sp,
                   const std::vector<double> &gx, int side, bool exact_on_surface,
                   std::vector<double> &f, std::vector<double> &f_scale,
                   std::vector<std::size_t> &f_terms, bool &used_limit) {
    used_limit = false;
    integ.flows_with_scale(t, x, f.data(), f_scale.data(), f_terms.data());
    if (!exact_on_surface || side == 0 || sp.empty())
        return;
    double norm2 = 0.0;
    double x_scale = 1.0;
    for (std::size_t i = 0; i < sp.size(); ++i) {
        norm2 += gx[i] * gx[i];
        x_scale = std::max(x_scale, std::fabs(x[sp[i]]));
    }
    if (!(norm2 > 0.0) || !std::isfinite(norm2))
        return;
    const double norm = std::sqrt(norm2);
    const double delta = std::ldexp(1.0, -40) * x_scale;
    const auto eval_at = [&](double mult, std::vector<double> &out) {
        std::vector<double> xp(x, x + n);
        const double step = static_cast<double>(side) * mult * delta / norm;
        for (std::size_t i = 0; i < sp.size(); ++i)
            xp[static_cast<std::size_t>(sp[i])] += step * gx[i];
        out.assign(static_cast<std::size_t>(n), 0.0);
        integ.flows(t, xp.data(), out.data());
    };
    std::vector<double> fh, f1, f2;
    eval_at(0.5, fh);
    eval_at(1.0, f1);
    eval_at(2.0, f2);
    const double eps = std::numeric_limits<double>::epsilon();
    for (int i = 0; i < n; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        if (!std::isfinite(fh[ui]) || !std::isfinite(f1[ui]) || !std::isfinite(f2[ui]))
            continue;
        const double mag = std::max(std::fabs(f1[ui]), 1.0);
        const double d_lo = std::fabs(f1[ui] - fh[ui]);
        const double d_hi = std::fabs(f2[ui] - f1[ui]);
        // Must be converging to a finite limit as step halves (rules out log(x), 1/x).
        // When f[ui] is non-finite on the surface, require tight rounding-level
        // convergence (64*eps*mag) so scaled logarithmic poles like 1e5 + 1e-7*log(x)
        // never bypass D8's solver.branch_not_finite refusal.
        const double conv_floor = (!std::isfinite(f[ui]) ? 64.0 * eps : 1e-12) * mag;
        if (!(d_lo <= 1e-4 * mag && d_lo <= 0.75 * d_hi + conv_floor))
            continue;
        const double limit = 2.0 * fh[ui] - f1[ui];
        const double tol = 100.0 * std::max(d_hi, 1e-12 * mag);
        if (!std::isfinite(f[ui]) || std::fabs(f[ui] - limit) > tol) {
            f[ui] = limit;
            f_scale[ui] = std::max(f_scale[ui], std::fabs(limit));
            if (f_terms[ui] == 0 && limit != 0.0)
                f_terms[ui] = 1;
            used_limit = true;
        }
    }
}

struct SurfaceTask {
    int surface = -1;
    double boundary = 0.0;
    bool exact_on = false;
    int parked_exit_side = 0; // non-zero if a parked switch strictly left 0 to this side
    std::vector<double> v_neg;
    std::vector<double> v_zero;
    std::vector<double> v_pos;
    bool two_sided = true;
    int written_side = -1; // valid when two_sided == true: +1 or -1
    std::vector<int> sp;
    std::vector<double> gx;
    double gt = 0.0;
};

// Runs G9 classification (contract G9, D13, D16) for the surfaces in `tasks`
// at `(t, x)`. Flips the slots on `host` and notifies `integ`. If a one-sided
// surface limit differed from f(t, x), writes it to `limit_f` and sets
// `has_limit = true`. Returns whether any slot changed, and sets `rhs_changed`
// if any in-RHS slot changed.
bool classify_surfaces(Integrator &integ, Host &host, const HeldPlan &plan, double t,
                       const double *x, std::vector<SurfaceTask> &tasks, bool &rhs_changed,
                       std::vector<double> &limit_f, bool &has_limit) {
    rhs_changed = false;
    has_limit = false;
    if (tasks.empty())
        return false;
    const int n = integ.size();
    const std::size_t m = tasks.size();

    // Fill boundary values, two-sidedness, and gradients for each surface.
    for (SurfaceTask &tk : tasks) {
        const HeldRoot &root = plan.roots[static_cast<std::size_t>(tk.surface)];
        const std::size_t ns_slots = root.slots.size();
        tk.v_neg.resize(ns_slots);
        tk.v_zero.resize(ns_slots);
        tk.v_pos.resize(ns_slots);
        bool all_neg = true;
        bool all_pos = true;
        for (std::size_t j = 0; j < ns_slots; ++j) {
            const double scale = host.eval_roundn_scale(tk.surface, static_cast<int>(j), t, x);
            slot_values_at_boundary(root.slots[j], tk.boundary, scale, tk.v_neg[j], tk.v_zero[j],
                                    tk.v_pos[j]);
            all_neg = all_neg && (tk.v_zero[j] == tk.v_neg[j]);
            all_pos = all_pos && (tk.v_zero[j] == tk.v_pos[j]);
        }
        if (all_pos && !all_neg) {
            tk.two_sided = true;
            tk.written_side = +1;
        } else if (all_neg && !all_pos) {
            tk.two_sided = true;
            tk.written_side = -1;
        } else if (all_neg && all_pos) {
            tk.two_sided = true;
            tk.written_side = +1;
        } else {
            tk.two_sided = false;
            tk.written_side = 0;
        }
        host.eval_root_grad(tk.surface, t, x, tk.sp, tk.gx, tk.gt);
    }

    // Directed dependency graph: edge a -> b when surface `a` reads a species
    // whose RHS is affected by surface `b` (`b` must be classified before `a`).
    // Tarjan's SCC decomposes into strongly connected components in topological
    // order (dependencies first), so one-way cascades (like `parked_zero_window`
    // where `q - A` feeds `B`'s rate law while `B = 0` feeds only `Y`) classify
    // sequentially without false ambiguity, while mutually coupled surfaces
    // (`joint_pair`, `joint_corner`) classify jointly (D16).
    std::vector<std::vector<std::size_t>> dep_on(m);
    if (m > 1) {
        std::vector<std::unordered_set<int>> reads_sp(m);
        std::vector<std::unordered_set<int>> affects_sp(m);
        for (std::size_t a = 0; a < m; ++a) {
            for (int s : tasks[a].sp)
                reads_sp[a].insert(s);
            const HeldRoot &root = plan.roots[static_cast<std::size_t>(tasks[a].surface)];
            for (const HeldRootSlot &sl : root.slots)
                for (int s : sl.affects)
                    affects_sp[a].insert(s);
        }
        auto intersects = [](const std::unordered_set<int> &u, const std::unordered_set<int> &v) {
            if (u.size() > v.size()) {
                for (int e : v)
                    if (u.count(e))
                        return true;
                return false;
            }
            for (int e : u)
                if (v.count(e))
                    return true;
            return false;
        };
        for (std::size_t a = 0; a < m; ++a) {
            for (std::size_t b = 0; b < m; ++b) {
                if (a != b && intersects(reads_sp[a], affects_sp[b])) {
                    dep_on[a].push_back(b);
                }
            }
        }
    }

    // Tarjan's SCC: emits SCCs with dependencies first.
    std::vector<std::vector<std::size_t>> sccs;
    {
        std::vector<int> disc(m, -1), low(m, 0);
        std::vector<bool> on_stack(m, false);
        std::vector<std::size_t> tarjan_stack;
        int timer = 0;
        std::function<void(std::size_t)> dfs = [&](std::size_t u) {
            disc[u] = low[u] = timer++;
            tarjan_stack.push_back(u);
            on_stack[u] = true;
            for (std::size_t v : dep_on[u]) {
                if (disc[v] < 0) {
                    dfs(v);
                    low[u] = std::min(low[u], low[v]);
                } else if (on_stack[v]) {
                    low[u] = std::min(low[u], disc[v]);
                }
            }
            if (low[u] == disc[u]) {
                std::vector<std::size_t> comp;
                while (true) {
                    const std::size_t w = tarjan_stack.back();
                    tarjan_stack.pop_back();
                    on_stack[w] = false;
                    comp.push_back(w);
                    if (w == u)
                        break;
                }
                std::sort(comp.begin(), comp.end());
                sccs.push_back(std::move(comp));
            }
        };
        for (std::size_t i = 0; i < m; ++i) {
            if (disc[i] < 0)
                dfs(i);
        }
    }

    // Helper: set a surface's slots to side (-1, 0, or +1) and update dependents.
    auto set_surface_side = [&](const SurfaceTask &tk, int side, std::vector<HeldFlip> &flips) {
        const HeldRoot &root = plan.roots[static_cast<std::size_t>(tk.surface)];
        for (std::size_t j = 0; j < root.slots.size(); ++j) {
            const double val = side < 0 ? tk.v_neg[j] : (side > 0 ? tk.v_pos[j] : tk.v_zero[j]);
            flips.push_back(HeldFlip{root.slots[j].slot, val, root.slots[j].in_rhs, {}, {}});
        }
    };

    // Snapshot original slot values (both rooted and dependent) before classification.
    std::vector<HeldFlip> orig_flips;
    for (const SurfaceTask &tk : tasks) {
        const HeldRoot &root = plan.roots[static_cast<std::size_t>(tk.surface)];
        for (const HeldRootSlot &sl : root.slots)
            orig_flips.push_back(HeldFlip{sl.slot, host.branch(sl.slot), sl.in_rhs, {}, {}});
    }
    std::vector<double> orig_dep_vals;
    orig_dep_vals.reserve(plan.dependents.size());
    for (const HeldDependent &dep : plan.dependents)
        orig_dep_vals.push_back(host.branch(dep.slot));

    std::vector<int> chosen_side(m, 0);
    std::vector<double> f(static_cast<std::size_t>(n), 0.0);
    std::vector<double> f_scale(static_cast<std::size_t>(n), 0.0);
    std::vector<std::size_t> f_terms(static_cast<std::size_t>(n), 0);

    // Normal speed dg/dt along flow f: exact sparse dot product when g_x / g_t
    // are known, or directional derivative along (t + h, x + h*f) for symbols
    // without symbolic partials (such as SBML `rateOf(S)`).
    auto task_gdot = [&](const SurfaceTask &tk, const std::vector<double> &fv,
                         const std::vector<double> &fs, const std::vector<std::size_t> &ft) {
        if (!tk.sp.empty() || tk.gt != 0.0)
            return sparse_gdot(tk.sp, tk.gx, tk.gt, fv, fs, ft);
        const double h = 1e-7 * std::max(1.0, std::fabs(t));
        std::vector<double> xp(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
            xp[static_cast<std::size_t>(i)] = x[i] + h * fv[static_cast<std::size_t>(i)];
        const double g0 = host.eval_root(tk.surface, t, x);
        const double g1 = host.eval_root(tk.surface, t + h, xp.data());
        const double rate = (std::isfinite(g0) && std::isfinite(g1)) ? (g1 - g0) / h : 0.0;
        crossing::Sum s;
        s.value = rate;
        s.scale = std::fabs(rate);
        s.terms = rate != 0.0 ? 1 : 0;
        return s;
    };

    auto sum_finite = [](const std::vector<double> &fv, const crossing::Sum &gd) {
        return std::isfinite(gd.value) && std::isfinite(gd.scale) && all_finite(fv);
    };

    // Track which task (if any) requested a one-sided surface limit so we can
    // recompute it cleanly on the final settled branches if multiple surfaces flip.
    int limit_task_idx = -1;

    // Process SCCs in topological order (dependencies first).
    for (const std::vector<std::size_t> &comp : sccs) {
        if (comp.size() == 1) {
            const std::size_t idx = comp[0];
            const SurfaceTask &tk = tasks[idx];
            const HeldRoot &root = plan.roots[static_cast<std::size_t>(tk.surface)];
            std::vector<int> slot_ids;
            for (const HeldRootSlot &sl : root.slots)
                slot_ids.push_back(sl.slot);

            auto eval_side = [&](int side, std::vector<double> &f_out, std::vector<double> &fs_out,
                                 std::vector<std::size_t> &ft_out, bool &used_lim) {
                std::vector<HeldFlip> fl;
                set_surface_side(tk, side, fl);
                host.flip(fl);
                bool dep_rhs = false;
                host.update_dependents(t, x, dep_rhs);
                integ.parameters_changed();
                flows_on_side(integ, t, x, n, tk.sp, tk.gx, side, tk.exact_on, f_out, fs_out,
                              ft_out, used_lim);
                return task_gdot(tk, f_out, fs_out, ft_out);
            };

            if (tk.two_sided) {
                const int w_side = tk.written_side;
                const int o_side = -w_side;
                std::vector<double> f_w(static_cast<std::size_t>(n)),
                    fs_w(static_cast<std::size_t>(n));
                std::vector<std::size_t> ft_w(static_cast<std::size_t>(n));
                bool lim_w = false;
                const crossing::Sum gdot_w = eval_side(w_side, f_w, fs_w, ft_w, lim_w);

                std::vector<double> f_o(static_cast<std::size_t>(n)),
                    fs_o(static_cast<std::size_t>(n));
                std::vector<std::size_t> ft_o(static_cast<std::size_t>(n));
                bool lim_o = false;
                const crossing::Sum gdot_o = eval_side(o_side, f_o, fs_o, ft_o, lim_o);

                const bool w_ok = sum_finite(f_w, gdot_w);
                const bool o_ok = sum_finite(f_o, gdot_o);
                if (!w_ok) {
                    // Written branch is non-finite on the surface: pick W so
                    // check_flows raises D8's solver.branch_not_finite rather
                    // than misclassifying NaN as a slide.
                    chosen_side[idx] = w_side;
                } else if (!o_ok) {
                    const int w_sgn = w_side * crossing::sign_beyond_rounding(gdot_w);
                    chosen_side[idx] = (w_sgn < 0) ? o_side : w_side;
                    if (chosen_side[idx] == w_side && lim_w) {
                        limit_f = f_w;
                        has_limit = true;
                        limit_task_idx = static_cast<int>(idx);
                    }
                } else {
                    crossing::OnSurface on;
                    on.written = w_side;
                    on.other = o_side;
                    on.written_side = w_side;
                    on.written_speed = gdot_w;
                    on.other_speed = gdot_o;
                    const crossing::Side res = crossing::side_on_surface(on);
                    if (res.motion == crossing::Motion::Slides) {
                        host.refuse_slide(t, slot_ids);
                    }
                    chosen_side[idx] = res.branch;
                    // If this was a parked exit where both speeds still read 0 right at
                    // t_exit, follow the side it strictly exited onto.
                    if (res.motion == crossing::Motion::Parks && tk.parked_exit_side != 0) {
                        chosen_side[idx] = tk.parked_exit_side;
                    }
                    if (res.motion != crossing::Motion::Parks) {
                        if (chosen_side[idx] == w_side && lim_w) {
                            limit_f = f_w;
                            has_limit = true;
                            limit_task_idx = static_cast<int>(idx);
                        } else if (chosen_side[idx] == o_side && lim_o) {
                            limit_f = f_o;
                            has_limit = true;
                            limit_task_idx = static_cast<int>(idx);
                        }
                    }
                }
            } else {
                // 3-state surface (Eq, Ne, Sgn, or mixed Gt/Ge on same surface).
                std::vector<double> f_0(static_cast<std::size_t>(n)),
                    fs_0(static_cast<std::size_t>(n));
                std::vector<std::size_t> ft_0(static_cast<std::size_t>(n));
                bool lim_0 = false;
                const crossing::Sum gdot_0 = eval_side(0, f_0, fs_0, ft_0, lim_0);
                if (!sum_finite(f_0, gdot_0)) {
                    chosen_side[idx] = 0;
                } else {
                    const int s0 = crossing::sign_beyond_rounding(gdot_0);
                    if (s0 == 0) {
                        chosen_side[idx] = tk.parked_exit_side != 0 ? tk.parked_exit_side : 0;
                    } else {
                        const int target_side = s0 > 0 ? +1 : -1;
                        std::vector<double> f_t(static_cast<std::size_t>(n)),
                            fs_t(static_cast<std::size_t>(n));
                        std::vector<std::size_t> ft_t(static_cast<std::size_t>(n));
                        bool lim_t = false;
                        const crossing::Sum gdot_t = eval_side(target_side, f_t, fs_t, ft_t, lim_t);
                        if (sum_finite(f_t, gdot_t)) {
                            const int st = crossing::sign_beyond_rounding(gdot_t);
                            if (st * target_side < 0) {
                                host.refuse_slide(t, slot_ids);
                            }
                        }
                        chosen_side[idx] = target_side;
                        if (lim_t) {
                            limit_f = f_t;
                            has_limit = true;
                            limit_task_idx = static_cast<int>(idx);
                        }
                    }
                }
            }
            // Leave this single surface at its chosen side before continuing.
            std::vector<HeldFlip> apply;
            set_surface_side(tk, chosen_side[idx], apply);
            host.flip(apply);
            bool dep_rhs = false;
            host.update_dependents(t, x, dep_rhs);
            integ.parameters_changed();
            continue;
        }

        // Coupled component of size k >= 2 (G9 joint classification, D16).
        const std::size_t k = comp.size();
        if (k > 8) {
            throw std::runtime_error(
                "run_held: too many coupled state switches on their surfaces at one instant (" +
                std::to_string(k) + " > 8)");
        }
        std::vector<int> all_slots;
        for (std::size_t idx : comp) {
            const HeldRoot &root = plan.roots[static_cast<std::size_t>(tasks[idx].surface)];
            for (const HeldRootSlot &sl : root.slots)
                all_slots.push_back(sl.slot);
        }

        // Candidate sides per surface in the component: {-1, +1} for two-sided,
        // {-1, 0, +1} for 3-state.
        std::vector<std::vector<int>> choices(k);
        std::size_t total_combos = 1;
        for (std::size_t p = 0; p < k; ++p) {
            if (tasks[comp[p]].two_sided) {
                choices[p] = {-1, +1};
            } else {
                choices[p] = {-1, 0, +1};
            }
            total_combos *= choices[p].size();
        }

        std::vector<std::vector<int>> valid;
        std::vector<std::vector<int>> valid_sgs;
        std::vector<std::vector<int>> nonfinite_assigns;
        std::vector<int> written_vec(k);
        for (std::size_t p = 0; p < k; ++p)
            written_vec[p] = tasks[comp[p]].written_side;

        std::vector<int> assign(k, 0);
        std::vector<int> assign_sg(k, 0);
        for (std::size_t mask = 0; mask < total_combos; ++mask) {
            std::size_t tmp = mask;
            std::vector<HeldFlip> fl;
            for (std::size_t p = 0; p < k; ++p) {
                const auto &ch = choices[p];
                assign[p] = ch[tmp % ch.size()];
                tmp /= ch.size();
                set_surface_side(tasks[comp[p]], assign[p], fl);
            }
            host.flip(fl);
            bool dep_rhs = false;
            host.update_dependents(t, x, dep_rhs);
            integ.parameters_changed();
            integ.flows_with_scale(t, x, f.data(), f_scale.data(), f_terms.data());

            if (!all_finite(f)) {
                nonfinite_assigns.push_back(assign);
                continue;
            }
            bool ok = true;
            bool any_nan = false;
            for (std::size_t p = 0; p < k; ++p) {
                const SurfaceTask &tk = tasks[comp[p]];
                const crossing::Sum gd = task_gdot(tk, f, f_scale, f_terms);
                if (!std::isfinite(gd.value) || !std::isfinite(gd.scale)) {
                    any_nan = true;
                    ok = false;
                    break;
                }
                const int sg = crossing::sign_beyond_rounding(gd);
                assign_sg[p] = sg;
                if (assign[p] == 0) {
                    if (sg != 0) {
                        ok = false;
                        break;
                    }
                } else if (!tk.two_sided) {
                    if (assign[p] * sg <= 0) {
                        ok = false;
                        break;
                    }
                } else if (assign[p] * sg < 0) {
                    ok = false;
                    break;
                }
            }
            if (any_nan) {
                nonfinite_assigns.push_back(assign);
            } else if (ok) {
                valid.push_back(assign);
                valid_sgs.push_back(assign_sg);
            }
        }

        std::vector<int> pick;
        if (valid.empty()) {
            if (!nonfinite_assigns.empty()) {
                // Defer non-finite branch refusal to check_flows (D8) rather
                // than misreporting a sliding mode.
                auto it =
                    std::find(nonfinite_assigns.begin(), nonfinite_assigns.end(), written_vec);
                pick = (it != nonfinite_assigns.end()) ? *it : nonfinite_assigns[0];
            } else {
                host.refuse_slide(t, all_slots);
            }
        } else if (valid.size() == 1) {
            pick = valid[0];
        } else {
            // Multiple valid solutions: D13 allows W if W itself is valid;
            // otherwise filter out parked-on-O solutions where W also holds
            // (G9 case 5), and refuse with solver.branch_not_unique if still
            // ambiguous (D16, joint_corner).
            auto it = std::find(valid.begin(), valid.end(), written_vec);
            if (it != valid.end()) {
                pick = *it;
            } else {
                std::vector<std::size_t> preferred;
                for (std::size_t vi = 0; vi < valid.size(); ++vi) {
                    bool prefers_w_on_park = true;
                    for (std::size_t p = 0; p < k; ++p) {
                        if (valid_sgs[vi][p] == 0 && valid[vi][p] != written_vec[p]) {
                            prefers_w_on_park = false;
                            break;
                        }
                    }
                    if (prefers_w_on_park)
                        preferred.push_back(vi);
                }
                if (preferred.size() == 1) {
                    pick = valid[preferred[0]];
                } else {
                    host.refuse_branch_not_unique(t, all_slots);
                }
            }
        }
        std::vector<HeldFlip> apply;
        for (std::size_t p = 0; p < k; ++p) {
            chosen_side[comp[p]] = pick[p];
            set_surface_side(tasks[comp[p]], pick[p], apply);
        }
        host.flip(apply);
        bool dep_rhs = false;
        host.update_dependents(t, x, dep_rhs);
        integ.parameters_changed();
    }

    // Check which slots actually changed compared to before classification.
    bool any_changed = false;
    std::vector<HeldFlip> final_flips;
    std::size_t oi = 0;
    for (std::size_t idx = 0; idx < m; ++idx) {
        const SurfaceTask &tk = tasks[idx];
        const HeldRoot &root = plan.roots[static_cast<std::size_t>(tk.surface)];
        for (std::size_t j = 0; j < root.slots.size(); ++j) {
            const double nv = chosen_side[idx] < 0
                                  ? tk.v_neg[j]
                                  : (chosen_side[idx] > 0 ? tk.v_pos[j] : tk.v_zero[j]);
            const double ov = orig_flips[oi++].value;
            const bool diff = !(nv == ov || (std::isnan(nv) && std::isnan(ov)));
            if (diff) {
                any_changed = true;
                if (root.slots[j].in_rhs)
                    rhs_changed = true;
            }
            final_flips.push_back(HeldFlip{root.slots[j].slot, nv, root.slots[j].in_rhs, {}, {}});
        }
    }
    host.flip(final_flips);
    bool dep_rhs = false;
    host.update_dependents(t, x, dep_rhs);
    for (std::size_t k = 0; k < plan.dependents.size(); ++k) {
        const double nv = host.branch(plan.dependents[k].slot);
        const double ov = orig_dep_vals[k];
        if (!(nv == ov || (std::isnan(nv) && std::isnan(ov)))) {
            any_changed = true;
            if (plan.dependents[k].in_rhs)
                rhs_changed = true;
        }
    }
    integ.parameters_changed();
    // If multiple surfaces were classified together and an earlier surface
    // captured a one-sided limit, recompute it on the final settled branches so
    // it never carries stale flows from another surface's old branch.
    if (has_limit && limit_task_idx >= 0 && m > 1) {
        const SurfaceTask &ltk = tasks[static_cast<std::size_t>(limit_task_idx)];
        bool recomputed = false;
        flows_on_side(integ, t, x, n, ltk.sp, ltk.gx,
                      chosen_side[static_cast<std::size_t>(limit_task_idx)], ltk.exact_on, limit_f,
                      f_scale, f_terms, recomputed);
        has_limit = recomputed;
    }
    return any_changed;
}

// Re-evaluates all rooted surfaces after a flip (or at the start of the run):
// off-surface roots whose slots no longer match `u` update immediately; roots
// sitting exactly on a surface are collected and classified by G9.
bool settle_roots(Integrator &integ, Host &host, const HeldPlan &plan, double t, const double *x,
                  const std::vector<RootHit> &hits, bool &rhs_changed, bool &root_changed,
                  std::vector<double> &limit_f, bool &has_limit) {
    rhs_changed = false;
    root_changed = false;
    has_limit = false;
    const int nr = host.n_roots();
    if (nr == 0)
        return false;

    std::vector<bool> hit_surface(static_cast<std::size_t>(nr), false);
    std::vector<SurfaceTask> tasks;

    // 1. Add every surface reported by the integrator's RootHit list.
    for (const RootHit &h : hits) {
        if (h.surface < 0 || h.surface >= nr || hit_surface[static_cast<std::size_t>(h.surface)])
            continue;
        hit_surface[static_cast<std::size_t>(h.surface)] = true;
        const HeldRoot &root = plan.roots[static_cast<std::size_t>(h.surface)];
        const double u = host.eval_root(h.surface, t, x);
        SurfaceTask tk;
        tk.surface = h.surface;
        if (root.surface_kind == HeldSurfaceKind::Zero) {
            tk.boundary = 0.0;
            tk.exact_on = (u == 0.0);
            if (h.parked_exit && u != 0.0) {
                tk.parked_exit_side = u > 0.0 ? +1 : -1;
            }
        } else {
            const double scale = host.eval_roundn_scale(h.surface, 0, t, x);
            double lo = 0.0, hi = 0.0;
            cell_bounds_of(root, host.branch(root.slots[0].slot), scale, lo, hi);
            if (h.boundary < 0 && std::isfinite(lo)) {
                tk.boundary = lo;
            } else if (h.boundary > 0 && std::isfinite(hi)) {
                tk.boundary = hi;
            } else {
                double bv = 0.0;
                tk.boundary = on_exact_surface(root, u, bv) ? bv : std::round(u);
            }
            tk.exact_on = (u == tk.boundary);
        }
        tasks.push_back(std::move(tk));
    }

    // 2. Check all other rooted surfaces: any sitting exactly on a surface
    //    joins `tasks` (e.g., a parked switch when a time switch or another
    //    root flips); any off-surface switch whose slot disagrees with `u`
    //    (e.g., `mod_state`'s `X % 1 < 0.5` after `b_mod` flipped) updates.
    bool any_changed = false;
    auto sweep_others = [&]() {
        std::vector<HeldFlip> direct_flips;
        for (int r = 0; r < nr; ++r) {
            if (hit_surface[static_cast<std::size_t>(r)])
                continue;
            const HeldRoot &root = plan.roots[static_cast<std::size_t>(r)];
            const double u = host.eval_root(r, t, x);
            double bv = 0.0;
            if (on_exact_surface(root, u, bv)) {
                hit_surface[static_cast<std::size_t>(r)] = true;
                SurfaceTask tk;
                tk.surface = r;
                tk.boundary = bv;
                tk.exact_on = true;
                tasks.push_back(std::move(tk));
            } else {
                for (std::size_t j = 0; j < root.slots.size(); ++j) {
                    const HeldRootSlot &sl = root.slots[j];
                    const double scale = host.eval_roundn_scale(r, static_cast<int>(j), t, x);
                    const double want = slot_value_at(sl, u, scale);
                    const double cur = host.branch(sl.slot);
                    if (!(want == cur || (std::isnan(want) && std::isnan(cur)))) {
                        direct_flips.push_back(HeldFlip{sl.slot, want, sl.in_rhs, {}, {}});
                        any_changed = true;
                        root_changed = true;
                        if (sl.in_rhs)
                            rhs_changed = true;
                    }
                }
            }
        }
        if (!direct_flips.empty()) {
            host.flip(direct_flips);
            bool dep_rhs = false;
            if (host.update_dependents(t, x, dep_rhs)) {
                any_changed = true;
                rhs_changed = rhs_changed || dep_rhs;
            }
            integ.parameters_changed();
        }
    };

    sweep_others();

    if (!tasks.empty()) {
        // A root flip (e.g. mod_state's `b_mod`) can move another root's
        // residual (`0.5 - (X - b_mod)`); iterate until no new roots flip.
        for (int pass = 0; pass <= nr && !tasks.empty(); ++pass) {
            bool cls_rhs = false;
            std::vector<double> lim_pass;
            bool has_lim_pass = false;
            const bool cls_changed =
                classify_surfaces(integ, host, plan, t, x, tasks, cls_rhs, lim_pass, has_lim_pass);
            any_changed = any_changed || cls_changed;
            rhs_changed = rhs_changed || cls_rhs;
            if (cls_changed)
                root_changed = true;
            if (has_lim_pass) {
                limit_f = std::move(lim_pass);
                has_limit = true;
            } else if (pass > 0 && cls_rhs) {
                // A later cascade pass flipped an RHS slot without producing a
                // fresh limit, invalidating any earlier pass's limit vector.
                has_limit = false;
            }
            if (!cls_changed)
                break;
            tasks.clear();
            sweep_others();
        }
    }

    host.sync_root_cells(t, x);
    return any_changed;
}

} // namespace

void run(Integrator &integ, Host &host, const HeldPlan &plan, const std::vector<double> &t_out) {
    if (t_out.empty())
        return;
    const double t0 = t_out.front();
    const std::vector<Stop> stops = stops_of(plan, t0);
    const int n = integ.size();
    const int nc = integ.columns();
    const bool has_roots = host.n_roots() > 0;
    for (const HeldInstant &in : plan.instants)
        check_clocks(in, n);
    std::vector<double> f(static_cast<std::size_t>(n));
    std::vector<double> fs(static_cast<std::size_t>(n) * static_cast<std::size_t>(nc));

    // The right-hand side on branches just set, the columns' with it where
    // the integrator gives theirs, checked before the integrator is handed
    // them (D8).
    auto check_flows = [&](double t, const double *s, const std::vector<double> *lim = nullptr) {
        if (lim != nullptr) {
            host.require_finite(t, integ.state(), lim->data(), nullptr);
            return;
        }
        const bool cols = integ.flows(t, integ.state(), f.data(), nc > 0 ? s : nullptr,
                                      nc > 0 ? fs.data() : nullptr) &&
                          nc > 0;
        host.require_finite(t, integ.state(), f.data(), cols ? fs.data() : nullptr);
    };

    // At the start of a rooted run, classify any state/root_on_t switch on its
    // surface by G9 (contract G9, D13, D16) and sync root cells before stepping.
    std::vector<double> start_lim;
    bool has_start_lim = false;
    if (has_roots) {
        bool rhs_ch = false;
        bool root_ch = false;
        settle_roots(integ, host, plan, t0, integ.state(), {}, rhs_ch, root_ch, start_lim,
                     has_start_lim);
        if (has_start_lim)
            integ.set_restart_limit(t0, integ.state(), start_lim.data());
        if (rhs_ch || root_ch)
            integ.restart(t0, integ.state(), nc > 0 ? integ.sensitivities() : nullptr);
        if (has_start_lim)
            integ.set_restart_limit(t0, integ.state(), start_lim.data());
    }

    // The branches the run starts on are the side after the start (D1 (a));
    // a model with none is today's, whose start the solver reads first.
    if (!plan.branches.empty())
        check_flows(t0, integ.sensitivities(), has_start_lim ? &start_lim : nullptr);
    if (has_roots)
        host.check_rest(t0, t0, t_out.back(), integ.state(), false);
    host.row(0, t0, integ.state(), integ.sensitivities());

    const double t_last = t_out.back();
    std::size_t k = 0;
    const int n_out = static_cast<int>(t_out.size());
    double t_prev_row = t0;

    // Applies scheduled stop `s` at `s.t`, returning whether a restart occurred.
    auto apply_stop = [&](const Stop &s, const std::vector<RootHit> &extra_hits) {
        const bool steps_on = s.t < t_last;
        bool restart = s.pulse;
        std::vector<double> s_after;
        if (s.instant != nullptr && !s.instant->flips.empty()) {
            const std::vector<HeldFlip> &flips = s.instant->flips;
            host.check_departing_instant_refusals(s.t, integ.state(), *s.instant);
            Jump jump(integ, host, *s.instant);
            const bool jumps = jump.any();
            if (jumps)
                jump.before(s.t, integ.state());
            host.flip(flips);
            bool dep_rhs = false;
            if (has_roots)
                host.update_dependents(s.t, integ.state(), dep_rhs);
            integ.parameters_changed();
            const bool rhs = dep_rhs || std::any_of(flips.begin(), flips.end(),
                                                    [](const HeldFlip &fl) { return fl.in_rhs; });
            if ((steps_on && rhs) || jumps) {
                integ.flows(s.t, integ.state(), f.data());
                if (!all_finite(f))
                    land_clocks(integ, host, *s.instant, s.t, f);
                host.require_finite(s.t, integ.state(), f.data(), nullptr);
                restart = true;
            } else if (rhs && !s.instant->clocks.empty()) {
                integ.flows(s.t, integ.state(), f.data());
                if (!all_finite(f))
                    land_clocks(integ, host, *s.instant, s.t, f);
            }
            if (jumps)
                s_after = jump.after(s.t, integ.state(), f);
            if (steps_on && rhs && nc > 0)
                check_flows(s.t, jumps ? s_after.data() : integ.sensitivities());
        }
        std::vector<double> lim;
        bool has_lim = false;
        if (has_roots) {
            if (!extra_hits.empty())
                host.check_departing_refusals(s.t, integ.state(), extra_hits);
            bool root_rhs = false;
            bool root_ch = false;
            settle_roots(integ, host, plan, s.t, integ.state(), extra_hits, root_rhs, root_ch, lim,
                         has_lim);
            if (steps_on && (root_rhs || root_ch)) {
                check_flows(s.t,
                            nc > 0 ? (s_after.empty() ? integ.sensitivities() : s_after.data())
                                   : nullptr,
                            has_lim ? &lim : nullptr);
                restart = true;
            }
        }
        if (restart) {
            if (nc > 0 && s_after.empty())
                s_after.assign(integ.sensitivities(),
                               integ.sensitivities() + static_cast<std::size_t>(n) * nc);
            integ.restart(s.t, integ.state(), nc > 0 ? s_after.data() : nullptr);
            if (has_lim)
                integ.set_restart_limit(s.t, integ.state(), lim.data());
        }
    };

    for (int i = 1; i < n_out; ++i) {
        host.tick();
        const double tout = t_out[static_cast<std::size_t>(i)];

        if (!has_roots) {
            // Fast path with no state/root_on_t roots: identical to #2052/#2054.
            for (; k < stops.size() && stops[k].t <= tout; ++k) {
                host.tick();
                const Stop &s = stops[k];
                if (integ.too_close(s.t)) {
                    host.in_band(integ.time(), s.t, integ.state());
                } else {
                    integ.advance(s.t, s.t);
                }
                apply_stop(s, {});
            }
            if (tout == integ.time()) {
                // Already on tout.
            } else if (integ.too_close(tout)) {
                host.in_band(integ.time(), tout, integ.state());
            } else {
                const double stop =
                    k < stops.size() ? stops[k].t : std::numeric_limits<double>::infinity();
                integ.advance(tout, stop);
            }
            host.row(i, tout, integ.state(), integ.sensitivities());
            continue;
        }

        // Rooted path: interleave scheduled stops and located state/root_on_t crossings.
        while (true) {
            host.tick();
            const double next_stop =
                k < stops.size() ? stops[k].t : std::numeric_limits<double>::infinity();
            const double target = std::min(tout, next_stop);

            if (integ.time() == target) {
                if (k < stops.size() && stops[k].t == target) {
                    apply_stop(stops[k], {});
                    ++k;
                    continue;
                }
                break;
            }
            if (integ.too_close(target)) {
                host.in_band(integ.time(), target, integ.state());
                if (k < stops.size() && stops[k].t == target) {
                    apply_stop(stops[k], {});
                    ++k;
                    continue;
                }
                break;
            }

            const AdvanceResult adv = integ.advance(tout, next_stop);
            if (adv.outcome == AdvanceOutcome::Root) {
                const double t_root = integ.time();
                // If a scheduled stop shares this exact instant, apply them as one batch (G7).
                if (k < stops.size() && stops[k].t == t_root) {
                    apply_stop(stops[k], adv.hits);
                    ++k;
                    if (t_root == tout && (k >= stops.size() || stops[k].t > tout))
                        break;
                    continue;
                }
                const bool steps_on = t_root < t_last;
                // Contract D8: refuse if a departing branch is marked not finite
                // on the surface just reached.
                host.check_departing_refusals(t_root, integ.state(), adv.hits);
                // Check #1548 rest before flipping if a root landed at a receding/rest state.
                host.check_rest(t_root, t_prev_row, t_last, integ.state(), true);
                bool root_rhs = false;
                bool root_ch = false;
                std::vector<double> lim;
                bool has_lim = false;
                settle_roots(integ, host, plan, t_root, integ.state(), adv.hits, root_rhs, root_ch,
                             lim, has_lim);
                if (steps_on && (root_rhs || root_ch)) {
                    check_flows(t_root, nullptr, has_lim ? &lim : nullptr);
                    integ.restart(t_root, integ.state(), nullptr);
                    if (has_lim)
                        integ.set_restart_limit(t_root, integ.state(), lim.data());
                }
                // When no branch changed (grazing touch or 1-ulp interpolant
                // bounce), the ODE did not change: do not restart CVODES, so it
                // continues smoothly past `t_root` without re-triggering.
                if (t_root == tout && (k >= stops.size() || stops[k].t > tout))
                    break;
                continue;
            }

            // Reached `target` with no root.
            if (k < stops.size() && stops[k].t == target) {
                apply_stop(stops[k], {});
                ++k;
                if (target == tout && (k >= stops.size() || stops[k].t > tout))
                    break;
                continue;
            }
            break;
        }

        host.check_rest(tout, t_prev_row, t_last, integ.state(), false);
        t_prev_row = tout;
        host.row(i, tout, integ.state(), integ.sensitivities());
    }
}

} // namespace bngsim::held
