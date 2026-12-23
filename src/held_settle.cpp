// Which side of its surface each state switch of a held run is on. See held_settle.hpp.

#include "held_settle.hpp"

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
#include <utility>
#include <vector>

namespace bngsim::held {

using crossing::sparse_dot_plus_scaled;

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

namespace {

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

// The surface of `root` nearest the residual `u`: false where it has none.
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
    bool from_hit = false;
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
                       std::vector<double> &limit_f, bool &has_limit,
                       bool allow_second_order_cascade, std::vector<SettledSurface> *settled_out) {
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
    std::vector<bool> chosen_parked(m, false);
    std::vector<bool> chosen_d13(m, false);
    std::vector<bool> chosen_coupled(m, false);
    std::vector<bool> chosen_parked_cascade(m, false);
    std::vector<bool> chosen_flow_jumps(m, false);
    std::vector<std::vector<int>> chosen_scc_peers(m);
    std::vector<double> f(static_cast<std::size_t>(n), 0.0);
    std::vector<double> f_scale(static_cast<std::size_t>(n), 0.0);
    std::vector<std::size_t> f_terms(static_cast<std::size_t>(n), 0);

    // Checks whether two flow vectors differ beyond rounding in any species.
    auto flows_differ = [&](const std::vector<double> &fa, const std::vector<double> &fb) {
        for (int i = 0; i < n; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            if (!std::isfinite(fa[ui]) || !std::isfinite(fb[ui]))
                return true;
            crossing::Sum d;
            d.value = fa[ui] - fb[ui];
            d.scale = std::fabs(fa[ui]) + std::fabs(fb[ui]);
            d.terms = (fa[ui] != 0.0 ? 1 : 0) + (fb[ui] != 0.0 ? 1 : 0);
            if (!crossing::zero_to_within_rounding(d))
                return true;
        }
        return false;
    };

    // Second-order parked cascade probe (e.g. `parked_zero_window` where a bend
    // `q - A > 0` flips at t*, leaving B == 0 with B' = 0 and B'' = kp*a*q > 0).
    // Returns +1 / -1 if the flow strictly carries the parked surface off 0 at
    // (t + δ, x + δ·f), else 0.
    auto second_order_exit = [&](const SurfaceTask &tk, const std::vector<double> &f_now) -> int {
        if (!allow_second_order_cascade || !tk.exact_on || tk.from_hit)
            return 0;
        bool any_moving = false;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(f_now[static_cast<std::size_t>(i)]))
                return 0;
            if (f_now[static_cast<std::size_t>(i)] != 0.0)
                any_moving = true;
        }
        if (!any_moving)
            return 0;
        const double delta = 1e-7 * std::max(1.0, std::fabs(t));
        std::vector<double> x_ahead(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
            x_ahead[static_cast<std::size_t>(i)] =
                x[i] + delta * f_now[static_cast<std::size_t>(i)];
        std::vector<double> fa(static_cast<std::size_t>(n), 0.0);
        std::vector<double> fas(static_cast<std::size_t>(n), 0.0);
        std::vector<std::size_t> fat(static_cast<std::size_t>(n), 0);
        integ.flows_with_scale(t + delta, x_ahead.data(), fa.data(), fas.data(), fat.data());
        if (!all_finite(fa))
            return 0;
        std::vector<int> sp_a;
        std::vector<double> gx_a;
        double gt_a = 0.0;
        host.eval_root_grad(tk.surface, t + delta, x_ahead.data(), sp_a, gx_a, gt_a);
        const crossing::Sum gd_a = (!sp_a.empty() || gt_a != 0.0)
                                       ? sparse_dot_plus_scaled(sp_a, gx_a, fa, fas, fat, gt_a)
                                       : crossing::Sum{};
        if (!std::isfinite(gd_a.value) || !std::isfinite(gd_a.scale))
            return 0;
        return crossing::sign_beyond_rounding(gd_a);
    };

    // Normal speed dg/dt along flow f: exact sparse dot product when g_x / g_t
    // are known, or directional derivative along (t + h, x + h*f) for symbols
    // without symbolic partials (such as SBML `rateOf(S)`).
    auto task_gdot = [&](const SurfaceTask &tk, const std::vector<double> &fv,
                         const std::vector<double> &fs, const std::vector<std::size_t> &ft) {
        if (!tk.sp.empty() || tk.gt != 0.0)
            return sparse_dot_plus_scaled(tk.sp, tk.gx, fv, fs, ft, tk.gt);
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
                    chosen_flow_jumps[idx] = flows_differ(f_w, f_o);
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
                    chosen_parked[idx] = (res.motion == crossing::Motion::Parks);
                    chosen_d13[idx] = res.more_than_one_solution;
                    // If this was a parked exit where both speeds still read 0 right at
                    // t_exit, follow the side it strictly exited onto.
                    if (res.motion == crossing::Motion::Parks && tk.parked_exit_side != 0) {
                        chosen_side[idx] = tk.parked_exit_side;
                        chosen_parked[idx] = false;
                    } else if (res.motion == crossing::Motion::Parks && !tk.from_hit &&
                               allow_second_order_cascade) {
                        // eval_side(o_side) left the model on o_side; ensure
                        // second_order_exit evaluates on chosen_side[idx].
                        if (chosen_side[idx] != o_side) {
                            std::vector<HeldFlip> back;
                            set_surface_side(tk, chosen_side[idx], back);
                            host.flip(back);
                            bool dep_rhs = false;
                            host.update_dependents(t, x, dep_rhs);
                            integ.parameters_changed();
                        }
                        const std::vector<double> &f_pick =
                            (chosen_side[idx] == w_side) ? f_w : f_o;
                        const int s2 = second_order_exit(tk, f_pick);
                        if (s2 != 0 && s2 != chosen_side[idx]) {
                            chosen_side[idx] = s2;
                            chosen_parked[idx] = false;
                            chosen_parked_cascade[idx] = true;
                        }
                    } else if (res.motion != crossing::Motion::Parks && !tk.from_hit &&
                               tk.exact_on && allow_second_order_cascade) {
                        chosen_parked_cascade[idx] = true;
                    }
                    if (!chosen_parked[idx]) {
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
                        if (tk.parked_exit_side != 0) {
                            chosen_side[idx] = tk.parked_exit_side;
                            chosen_parked[idx] = false;
                        } else {
                            const int s2 = second_order_exit(tk, f_0);
                            if (s2 != 0) {
                                chosen_side[idx] = s2;
                                chosen_parked[idx] = false;
                                chosen_parked_cascade[idx] = true;
                            } else {
                                chosen_side[idx] = 0;
                                chosen_parked[idx] = true;
                            }
                        }
                        if (chosen_side[idx] != 0) {
                            std::vector<double> f_t(static_cast<std::size_t>(n)),
                                fs_t(static_cast<std::size_t>(n));
                            std::vector<std::size_t> ft_t(static_cast<std::size_t>(n));
                            bool lim_t = false;
                            eval_side(chosen_side[idx], f_t, fs_t, ft_t, lim_t);
                            chosen_flow_jumps[idx] = flows_differ(f_0, f_t);
                        } else {
                            // Check whether either off-surface branch differs from f_0
                            // (for surface-start sensitivity refusal on Eq/Ne/Sgn).
                            std::vector<double> f_p(static_cast<std::size_t>(n)),
                                fs_p(static_cast<std::size_t>(n));
                            std::vector<std::size_t> ft_p(static_cast<std::size_t>(n));
                            bool lim_p = false;
                            eval_side(+1, f_p, fs_p, ft_p, lim_p);
                            chosen_flow_jumps[idx] = flows_differ(f_0, f_p);
                            if (!chosen_flow_jumps[idx]) {
                                eval_side(-1, f_p, fs_p, ft_p, lim_p);
                                chosen_flow_jumps[idx] = flows_differ(f_0, f_p);
                            }
                        }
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
                        chosen_flow_jumps[idx] = flows_differ(f_0, f_t);
                        chosen_side[idx] = target_side;
                        chosen_parked[idx] = false;
                        if (!tk.from_hit && tk.exact_on && allow_second_order_cascade)
                            chosen_parked_cascade[idx] = true;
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
        std::vector<int> pick_sgs;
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
            pick_sgs = valid_sgs[0];
        } else {
            // Multiple valid solutions: D13 allows W if W itself is valid;
            // otherwise filter out parked-on-O solutions where W also holds
            // (G9 case 5), and refuse with solver.branch_not_unique if still
            // ambiguous (D16, joint_corner).
            auto it = std::find(valid.begin(), valid.end(), written_vec);
            if (it != valid.end()) {
                const auto vi = static_cast<std::size_t>(it - valid.begin());
                pick = valid[vi];
                pick_sgs = valid_sgs[vi];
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
                    pick_sgs = valid_sgs[preferred[0]];
                } else {
                    host.refuse_branch_not_unique(t, all_slots);
                }
            }
        }
        std::vector<HeldFlip> apply;
        for (std::size_t p = 0; p < k; ++p) {
            const std::size_t idx = comp[p];
            chosen_side[idx] = pick[p];
            chosen_coupled[idx] = true;
            chosen_flow_jumps[idx] = true;
            if (p < pick_sgs.size() && pick_sgs[p] == 0)
                chosen_parked[idx] = true;
            for (std::size_t q = 0; q < k; ++q) {
                if (q != p)
                    chosen_scc_peers[idx].push_back(tasks[comp[q]].surface);
            }
            set_surface_side(tasks[idx], pick[p], apply);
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
        bool surf_flipped = false;
        bool surf_has_rhs_jump = false;
        bool surf_rhs_jump_flipped = false;
        for (std::size_t j = 0; j < root.slots.size(); ++j) {
            const double nv = chosen_side[idx] < 0
                                  ? tk.v_neg[j]
                                  : (chosen_side[idx] > 0 ? tk.v_pos[j] : tk.v_zero[j]);
            const double ov = orig_flips[oi++].value;
            const bool diff = !(nv == ov || (std::isnan(nv) && std::isnan(ov)));
            if (root.slots[j].in_rhs && root.slots[j].is_jump)
                surf_has_rhs_jump = true;
            if (diff) {
                any_changed = true;
                surf_flipped = true;
                if (root.slots[j].in_rhs) {
                    rhs_changed = true;
                    if (root.slots[j].is_jump)
                        surf_rhs_jump_flipped = true;
                }
            }
            final_flips.push_back(HeldFlip{root.slots[j].slot, nv, root.slots[j].in_rhs, {}, {}});
        }
        if (settled_out != nullptr) {
            SettledSurface ss;
            ss.surface = tk.surface;
            ss.exact_on = tk.exact_on;
            ss.from_hit = tk.from_hit;
            ss.from_parked_cascade = chosen_parked_cascade[idx];
            ss.flipped = surf_flipped;
            ss.has_rhs_jump = surf_has_rhs_jump;
            ss.rhs_jump_flipped = surf_rhs_jump_flipped;
            ss.parked = chosen_parked[idx];
            ss.more_than_one_solution = chosen_d13[idx];
            ss.was_coupled = chosen_coupled[idx];
            ss.flow_jumps_on_surface = chosen_flow_jumps[idx];
            ss.chosen_side = chosen_side[idx];
            ss.sp = tk.sp;
            ss.gx = tk.gx;
            ss.gt = tk.gt;
            ss.scc_surfaces = chosen_scc_peers[idx];
            settled_out->push_back(std::move(ss));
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

// Tells a surface's residual moved by another switch's flip, as `floor((t %
// 24)/6)`'s is from 4 to 0 where `t % 24` starts again, from one that stands
// where it did to within the rounding of the instant's place (G7's band).
class ResidualMove {
  public:
    ResidualMove(Integrator &integ, Host &host, double t, const double *x)
        : integ_(integ), host_(host), t_(t), x_(x) {}

    // How far apart two readings of surface `r` may be with no flip between.
    double band(int r, double u0, double u1) {
        const double size = std::fabs(u0) + std::fabs(u1);
        return kHeldRootTolUlps * std::numeric_limits<double>::epsilon() *
               (size + speed(r) * std::fabs(t_));
    }

    bool moved(int r, double u0, double u1) {
        if (u0 == u1 || (std::isnan(u0) && std::isnan(u1)))
            return false;
        if (!std::isfinite(u0) || !std::isfinite(u1))
            return true;
        return std::fabs(u1 - u0) > band(r, u0, u1);
    }

    // |g_x|·|f| + |g_t| on the branches now set.
    double speed(int r) {
        const auto un = static_cast<std::size_t>(integ_.size());
        std::vector<double> f(un, 0.0);
        std::vector<double> scale(un, 0.0);
        std::vector<std::size_t> terms(un, 0);
        integ_.flows_with_scale(t_, x_, f.data(), scale.data(), terms.data());
        std::vector<int> sp;
        std::vector<double> gx;
        double gt = 0.0;
        host_.eval_root_grad(r, t_, x_, sp, gx, gt);
        double v = std::fabs(gt);
        for (std::size_t k = 0; k < sp.size(); ++k)
            v += std::fabs(gx[k] * f[static_cast<std::size_t>(sp[k])]);
        return std::isfinite(v) ? v : 0.0;
    }

  private:
    Integrator &integ_;
    Host &host_;
    double t_;
    const double *x_;
};

// Which of `tasks` read a slot of another of them, so that its flip can move
// their residual, or turn it at a kink as `abs(X - q)`'s turns at 0: held back
// until that one is on its side. Two that read each other are left to be
// classified together.
std::vector<bool> readers_of_tasks(const HeldPlan &plan, const std::vector<SurfaceTask> &tasks) {
    std::vector<bool> held_back(tasks.size(), false);
    if (tasks.size() < 2)
        return held_back;
    std::map<int, std::size_t> task_of_slot;
    for (std::size_t k = 0; k < tasks.size(); ++k)
        for (const HeldRootSlot &sl : plan.roots[static_cast<std::size_t>(tasks[k].surface)].slots)
            task_of_slot[sl.slot] = k;
    std::vector<std::set<std::size_t>> reads(tasks.size());
    for (std::size_t k = 0; k < tasks.size(); ++k)
        for (const int slot : plan.roots[static_cast<std::size_t>(tasks[k].surface)].reads_slots) {
            const auto it = task_of_slot.find(slot);
            if (it != task_of_slot.end())
                reads[k].insert(it->second);
        }
    for (std::size_t a = 0; a < tasks.size(); ++a)
        for (const std::size_t b : reads[a])
            if (reads[b].count(a) == 0)
                held_back[a] = true;
    return held_back;
}

} // namespace

bool settle_roots(Integrator &integ, Host &host, const HeldPlan &plan, double t, const double *x,
                  const std::vector<RootHit> &hits, bool &rhs_changed, bool &root_changed,
                  std::vector<double> &limit_f, bool &has_limit, bool allow_second_order_cascade,
                  RootSettleInfo *info_out, const std::vector<double> *u_arrived) {
    rhs_changed = false;
    root_changed = false;
    has_limit = false;
    const int nr = host.n_roots();
    if (nr == 0)
        return false;

    // Snapshot initial values of all rooted slots before any flips when callers
    // need exact before/after flip lists for sensitivity jumps (issue #2055).
    std::map<int, double> slot_orig;
    std::map<int, int> slot_surface;
    std::map<int, bool> slot_in_rhs;
    std::map<int, bool> slot_is_jump;
    if (info_out != nullptr) {
        info_out->surfaces.clear();
        info_out->changed_flips.clear();
        info_out->changed_old.clear();
        info_out->changed_surface.clear();
        info_out->moved_off.clear();
        info_out->moved_onto.clear();
        for (int r = 0; r < nr; ++r) {
            const HeldRoot &root = plan.roots[static_cast<std::size_t>(r)];
            for (const HeldRootSlot &sl : root.slots) {
                if (slot_orig.find(sl.slot) == slot_orig.end()) {
                    slot_orig[sl.slot] = host.branch(sl.slot);
                    slot_surface[sl.slot] = r;
                    slot_in_rhs[sl.slot] = sl.in_rhs;
                    slot_is_jump[sl.slot] = sl.is_jump;
                }
            }
        }
    }

    std::vector<bool> hit_surface(static_cast<std::size_t>(nr), false);
    std::vector<SurfaceTask> tasks;
    // Each surface's residual now, and where its side was last read.
    std::vector<double> u_now;
    host.eval_roots(t, x, u_now);
    std::vector<double> u_read = u_arrived != nullptr ? *u_arrived : u_now;
    ResidualMove move(integ, host, t, x);

    // 1. Add every surface reported by the integrator's RootHit list.
    for (const RootHit &h : hits) {
        if (h.grazing_near_miss)
            continue;
        if (h.surface < 0 || h.surface >= nr || hit_surface[static_cast<std::size_t>(h.surface)])
            continue;
        const auto ur = static_cast<std::size_t>(h.surface);
        const double u = u_now[ur];
        if (move.moved(h.surface, u_read[ur], u)) {
            if (info_out != nullptr)
                info_out->moved_off.push_back(h.surface);
            continue;
        }
        hit_surface[ur] = true;
        const HeldRoot &root = plan.roots[ur];
        SurfaceTask tk;
        tk.surface = h.surface;
        tk.from_hit = true;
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
    std::set<int> direct_changed_slots;
    auto sweep_others = [&]() {
        // A flip here can move another surface's residual in turn.
        for (int sweep = 0; sweep <= nr; ++sweep) {
            for (int r = 0; r < nr; ++r) {
                const auto ur = static_cast<std::size_t>(r);
                if (!hit_surface[ur] || !move.moved(r, u_read[ur], u_now[ur]))
                    continue;
                hit_surface[ur] = false;
                tasks.erase(std::remove_if(tasks.begin(), tasks.end(),
                                           [&](const SurfaceTask &tk) { return tk.surface == r; }),
                            tasks.end());
                if (info_out != nullptr) {
                    info_out->moved_off.push_back(r);
                    std::vector<int> &onto = info_out->moved_onto;
                    onto.erase(std::remove(onto.begin(), onto.end(), r), onto.end());
                }
            }
            std::vector<HeldFlip> direct_flips;
            for (int r = 0; r < nr; ++r) {
                const auto ur = static_cast<std::size_t>(r);
                if (hit_surface[ur])
                    continue;
                const HeldRoot &root = plan.roots[ur];
                const double u = u_now[ur];
                double bv = 0.0;
                const bool exact = on_exact_surface(root, u, bv);
                // One another's flip moved onto a surface may stand beside it
                // by the rounding of the instant's place, where the flow takes
                // it across; one that stands still is on the side it is read on.
                const bool onto = move.moved(r, u_read[ur], u) &&
                                  (exact || (nearest_surface(root, u, bv) && move.speed(r) > 0.0 &&
                                             std::fabs(u - bv) <= move.band(r, u, bv)));
                u_read[ur] = u;
                if (exact || onto) {
                    hit_surface[ur] = true;
                    SurfaceTask tk;
                    tk.surface = r;
                    tk.boundary = bv;
                    tk.exact_on = exact;
                    tk.from_hit = false;
                    tasks.push_back(std::move(tk));
                    if (onto) {
                        for (const HeldRootSlot &sl : root.slots)
                            direct_changed_slots.insert(sl.slot);
                        if (info_out != nullptr)
                            info_out->moved_onto.push_back(r);
                    }
                    continue;
                }
                for (std::size_t j = 0; j < root.slots.size(); ++j) {
                    const HeldRootSlot &sl = root.slots[j];
                    const double scale = host.eval_roundn_scale(r, static_cast<int>(j), t, x);
                    const double want = slot_value_at(sl, u, scale);
                    const double cur = host.branch(sl.slot);
                    if (!(want == cur || (std::isnan(want) && std::isnan(cur)))) {
                        direct_flips.push_back(HeldFlip{sl.slot, want, sl.in_rhs, {}, {}});
                        direct_changed_slots.insert(sl.slot);
                        any_changed = true;
                        root_changed = true;
                        if (sl.in_rhs)
                            rhs_changed = true;
                    }
                }
            }
            if (direct_flips.empty())
                break;
            host.flip(direct_flips);
            bool dep_rhs = false;
            if (host.update_dependents(t, x, dep_rhs)) {
                any_changed = true;
                rhs_changed = rhs_changed || dep_rhs;
            }
            integ.parameters_changed();
            host.eval_roots(t, x, u_now);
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
            const bool cascade_ok = allow_second_order_cascade || pass > 0;
            const std::vector<bool> held_back = readers_of_tasks(plan, tasks);
            std::vector<SurfaceTask> later;
            if (std::find(held_back.begin(), held_back.end(), true) != held_back.end()) {
                std::vector<SurfaceTask> first;
                for (std::size_t k = 0; k < tasks.size(); ++k)
                    (held_back[k] ? later : first).push_back(std::move(tasks[k]));
                tasks = std::move(first);
            }
            const bool cls_changed =
                classify_surfaces(integ, host, plan, t, x, tasks, cls_rhs, lim_pass, has_lim_pass,
                                  cascade_ok, info_out != nullptr ? &info_out->surfaces : nullptr);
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
            if (!cls_changed && later.empty())
                break;
            tasks = std::move(later);
            host.eval_roots(t, x, u_now);
            sweep_others();
        }
    }

    if (info_out != nullptr) {
        for (const auto &[slot_id, ov] : slot_orig) {
            const double nv = host.branch(slot_id);
            if (!(nv == ov || (std::isnan(nv) && std::isnan(ov)))) {
                info_out->changed_flips.push_back(
                    HeldFlip{slot_id, nv, slot_in_rhs[slot_id], {}, {}});
                info_out->changed_old.push_back(ov);
                // Direct off-surface cascade flips (e.g. `mod_state`'s inner
                // comparison after `b_mod` stepped) carry surface = -1 so they
                // inherit the driving crossing's τ.
                const bool is_direct = direct_changed_slots.count(slot_id) > 0;
                info_out->changed_surface.push_back(is_direct ? -1 : slot_surface[slot_id]);
            }
        }
    }

    host.sync_root_cells(t, x);
    return any_changed;
}

} // namespace bngsim::held
