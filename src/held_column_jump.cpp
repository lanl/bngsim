// The sensitivity columns of a held run where its switches change. See held_column_jump.hpp.

#include "held_column_jump.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace bngsim::held {

using crossing::sparse_dot_plus;
using crossing::sparse_dot_plus_scaled;

double tau_of(const HeldFlip &fl, int j) {
    return fl.tau.empty() ? 0.0 : fl.tau[static_cast<std::size_t>(j)];
}

double moves_of(const HeldFlip &fl, int j) {
    return fl.moves.empty() ? 0.0 : fl.moves[static_cast<std::size_t>(j)];
}

double flip_rate_for_col(const HeldFlip &fl, int j) {
    const double tf = tau_of(fl, j);
    const double mf = moves_of(fl, j);
    return (tf != 0.0 || !std::isfinite(tf)) ? tf : mf;
}

std::vector<double> speeds_of(const HeldFlip &fl, int nc) {
    std::vector<double> speeds(static_cast<std::size_t>(nc), 0.0);
    for (int j = 0; j < nc; ++j)
        speeds[static_cast<std::size_t>(j)] = flip_rate_for_col(fl, j);
    return speeds;
}

bool slot_jumps(const HeldPlan &plan, int surface, int slot) {
    for (std::size_t r = 0; r < plan.roots.size(); ++r) {
        if (surface >= 0 && static_cast<std::size_t>(surface) < plan.roots.size() &&
            r != static_cast<std::size_t>(surface))
            continue;
        for (const HeldRootSlot &sl : plan.roots[r].slots)
            if (sl.slot == slot)
                return sl.is_jump;
    }
    return true;
}

bool Jump::any() const {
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
                                        " moves entries for " + std::to_string(nc_) + " columns");
        if (!fl.in_rhs)
            continue;
        for (int j = 0; j < nc_; ++j)
            if (jump_tau(fl, j) != 0.0) // NaN too: refused below
                return true;
    }
    return false;
}

void Jump::before(double t, const double *x) {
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

void Jump::seed(const std::vector<double> &s_before, const std::vector<double> &f_before,
                const std::vector<double> &old_vals) {
    s_before_ = s_before;
    f_before_ = f_before;
    old_ = old_vals;
}

std::vector<double> Jump::after(double t, const double *x, const std::vector<double> &f_after,
                                const std::vector<int> &extra_at_a_tie,
                                const std::vector<int> &extra_no_tau) {
    std::vector<double> s = s_before_;
    std::vector<int> at_a_tie;
    std::vector<int> no_tau;
    auto in_vec = [](const std::vector<int> &v, int j) {
        return std::find(v.begin(), v.end(), j) != v.end();
    };
    for (int j = 0; j < nc_; ++j) {
        if (in_vec(extra_no_tau, j)) {
            no_tau.push_back(j);
            continue;
        }
        if (in_vec(extra_at_a_tie, j)) {
            at_a_tie.push_back(j);
            continue;
        }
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
        host_.columns().refuse_columns(t, at_a_tie, no_tau);
    return s;
}

double Jump::jump_tau(const HeldFlip &fl, int j) const {
    const double tau = tau_of(fl, j);
    if (tau != 0.0)
        return tau;
    const double m = moves_of(fl, j);
    return m != 0.0 && std::isfinite(m) && integ_.frame_owns(j, m) ? m : 0.0;
}

std::vector<double> Jump::step(const double *s, const std::vector<double> &f_a,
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

bool Jump::flows_on(double t, const double *x, const std::vector<std::size_t> &on,
                    std::vector<double> &f) {
    auto hit = partial_.find(on);
    if (hit == partial_.end()) {
        std::vector<HeldFlip> set(in_.flips.begin(), in_.flips.end());
        for (std::size_t k = 0; k < set.size(); ++k)
            set[k].value = old_[k];
        for (std::size_t k : on)
            set[k].value = in_.flips[k].value;
        host_.flip(set);
        bool dep_rhs = false;
        host_.update_dependents(t, x, dep_rhs);
        integ_.parameters_changed();
        std::vector<double> got(n_, 0.0);
        integ_.flows(t, x, got.data());
        host_.flip(in_.flips);
        host_.update_dependents(t, x, dep_rhs);
        integ_.parameters_changed();
        hit = partial_.emplace(on, std::move(got)).first;
    }
    f = hit->second;
    return std::all_of(f.begin(), f.end(), [](double v) { return std::isfinite(v); });
}

bool Jump::both_orders(double t, const double *x, const double *s,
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

void columns_inside(Integrator &integ, Host &host, double t, const double *x,
                    const std::vector<double> &f, const double *s, std::vector<double> &fs) {
    const int n = integ.size();
    const auto un = static_cast<std::size_t>(n);
    const std::size_t m = un * static_cast<std::size_t>(integ.columns());
    if (!all_finite(f) || !std::all_of(s, s + m, [](double v) { return std::isfinite(v); }))
        return;
    double x_scale = 1.0;
    double f_max = 0.0;
    for (int i = 0; i < n; ++i) {
        x_scale = std::max(x_scale, std::fabs(x[i]));
        f_max = std::max(f_max, std::fabs(f[i]));
    }
    if (!(f_max > 0.0))
        return;
    const double h = std::ldexp(1.0, -40) * x_scale / f_max;
    std::vector<double> xp(x, x + n);
    for (std::size_t i = 0; i < un; ++i)
        xp[i] += h * f[i];
    std::vector<double> fp(un);
    std::vector<double> inside(m);
    if (!integ.flows(t, xp.data(), fp.data(), s, inside.data()))
        return;
    std::vector<double> start = fs;
    for (std::size_t off = 0; off < m; off += un) {
        const auto col = start.begin() + static_cast<std::ptrdiff_t>(off);
        if (!std::all_of(col, col + n, [](double v) { return std::isfinite(v); }))
            std::copy(inside.begin() + static_cast<std::ptrdiff_t>(off),
                      inside.begin() + static_cast<std::ptrdiff_t>(off + un), col);
    }
    if (!all_finite(start))
        return;
    std::exception_ptr refusal;
    try {
        host.require_finite(t, x, f.data(), fs.data());
    } catch (...) {
        refusal = std::current_exception();
    }
    if (refusal && integ.set_columns_start(t, x, s, start.data(), refusal))
        fs = std::move(start);
}

void watch_columns_past_surfaces(Integrator &integ, Host &host, const HeldPlan &plan, double t,
                                 const double *x, const double *s,
                                 const std::vector<SettledSurface> &surfaces) {
    const int n = integ.size();
    const int nc = integ.columns();
    if (nc <= 0 || s == nullptr)
        return;
    const auto un = static_cast<std::size_t>(n);
    for (const SettledSurface &ss : surfaces) {
        if (!ss.from_hit || !ss.flipped || ss.surface < 0 ||
            ss.surface >= static_cast<int>(plan.roots.size()) ||
            plan.roots[static_cast<std::size_t>(ss.surface)].surface_kind != HeldSurfaceKind::Zero)
            continue;
        std::vector<int> sp;
        std::vector<double> gx;
        double gt = 0.0;
        host.eval_root_grad(ss.surface, t, x, sp, gx, gt);
        double norm2 = 0.0;
        for (const double v : gx)
            norm2 += v * v;
        if (sp.empty() || !(norm2 > 0.0) || !std::isfinite(norm2))
            continue;
        std::vector<double> xs(x, x + n);
        double g = host.eval_root(ss.surface, t, x);
        for (int step = 0; step < 2 && g != 0.0 && std::isfinite(g); ++step) {
            for (std::size_t k = 0; k < sp.size(); ++k)
                xs[static_cast<std::size_t>(sp[k])] -= g * gx[k] / norm2;
            g = host.eval_root(ss.surface, t, xs.data());
        }
        if (g != 0.0)
            continue;
        double scale = 1.0;
        double moved = 0.0;
        for (const int i : sp) {
            const auto u = static_cast<std::size_t>(i);
            scale = std::max(scale, std::fabs(x[i]));
            moved = std::max(moved, std::fabs(xs[u] - x[i]));
        }
        if (!(moved < std::ldexp(scale, -20)))
            continue;
        std::vector<double> f_on(un);
        std::vector<double> fs_on(un * static_cast<std::size_t>(nc));
        if (!integ.flows(t, xs.data(), f_on.data(), s, fs_on.data()) || !all_finite(f_on) ||
            all_finite(fs_on))
            continue;
        std::exception_ptr refusal;
        try {
            host.require_finite(t, xs.data(), f_on.data(), fs_on.data());
        } catch (...) {
            refusal = std::current_exception();
        }
        if (refusal)
            integ.watch_columns_start(t, x, sp, refusal);
    }
}

bool taus_agree(double a, double b) {
    if (!std::isfinite(a) || !std::isfinite(b))
        return false;
    if (a == b)
        return true;
    crossing::Sum d;
    d.value = a - b;
    d.scale = std::fabs(a) + std::fabs(b);
    d.terms = (a != 0.0 ? 1 : 0) + (b != 0.0 ? 1 : 0);
    return crossing::zero_to_within_rounding(d);
}

RootTauInfo compute_root_tau(Integrator &integ, Host &host, const HeldPlan &plan, int surface,
                             bool grazing_near_miss, double t, double t_span, const double *x,
                             const std::vector<double> &s_before,
                             const std::vector<double> &f_before,
                             const std::vector<double> &f_before_scale,
                             const std::vector<std::size_t> &f_before_terms) {
    const int n = integ.size();
    const int nc = integ.columns();
    const HeldRoot &root = plan.roots[static_cast<std::size_t>(surface)];
    RootTauInfo out;
    out.surface = surface;
    out.reads_state = root.reads_state;
    out.grazing_near_miss = grazing_near_miss;
    for (const HeldRootSlot &sl : root.slots) {
        if (sl.in_rhs && sl.is_jump) {
            out.has_rhs_jump = true;
            break;
        }
    }
    host.eval_root_grad(surface, t, x, out.sp, out.gx, out.gt);
    std::vector<double> gp(static_cast<std::size_t>(nc), 0.0);
    host.columns().eval_root_gp(surface, t, x, gp);
    if (static_cast<int>(gp.size()) < nc)
        gp.resize(static_cast<std::size_t>(nc), 0.0);

    out.tau.assign(static_cast<std::size_t>(nc), 0.0);

    // Near-miss grazing dip (e.g. `graze_exact` undershooting by 1e-15): any
    // column whose numerator has a nonzero term moves the graze.
    if (grazing_near_miss) {
        out.grazing = true;
        for (int j = 0; j < nc; ++j) {
            const double *sj = s_before.data() + static_cast<std::size_t>(j) * n;
            const crossing::Sum num =
                sparse_dot_plus(out.sp, out.gx, sj, gp[static_cast<std::size_t>(j)]);
            if (num.terms > 0 && !crossing::zero_to_within_rounding(num))
                out.tau[static_cast<std::size_t>(j)] = std::numeric_limits<double>::quiet_NaN();
        }
        return out;
    }

    const crossing::Sum gdot =
        sparse_dot_plus_scaled(out.sp, out.gx, f_before, f_before_scale, f_before_terms, out.gt);
    const bool exact_graze = !std::isfinite(gdot.value) || !std::isfinite(gdot.scale) ||
                             crossing::zero_to_within_rounding(gdot);
    bool near_graze = exact_graze;

    const double tol_g = host.columns().root_tol_g(surface, x, out.sp, out.gx);
    if (!exact_graze && std::fabs(gdot.value) > 0.0) {
        out.sigma_t = tol_g / std::fabs(gdot.value);
        // #2055 comment 2 items 1 & 3: probe ġ along the old flow across ±δt
        // (one rest-band of location uncertainty) to catch both slightly
        // overshooting quadratic grazes (`graze_exact`) and cubic/higher-order
        // touches (`g ∝ (t - t*)³`) whose ġ vanishes inside the uncertainty
        // band, while staying invariant to linear/stiff transversal crossings.
        if (out.has_rhs_jump && tol_g > 0.0) {
            const double span_cap = (t_span > 0.0) ? (0.1 * t_span) : 0.1;
            const double dt_unc = std::min(held::kHeldRestBand * out.sigma_t, span_cap);
            if (dt_unc > 0.0) {
                auto probe_gdot = [&](double dir, double &val) -> bool {
                    const double tp = t + dir * dt_unc;
                    std::vector<double> xp(static_cast<std::size_t>(n));
                    for (int i = 0; i < n; ++i)
                        xp[static_cast<std::size_t>(i)] =
                            x[i] + dir * dt_unc * f_before[static_cast<std::size_t>(i)];
                    std::vector<double> fp(static_cast<std::size_t>(n), 0.0);
                    integ.flows(tp, xp.data(), fp.data());
                    if (!all_finite(fp))
                        return false;
                    std::vector<int> spp;
                    std::vector<double> gxp;
                    double gtp = 0.0;
                    host.eval_root_grad(surface, tp, xp.data(), spp, gxp, gtp);
                    double gd = gtp;
                    for (std::size_t k = 0; k < spp.size(); ++k)
                        gd += gxp[k] * fp[static_cast<std::size_t>(spp[k])];
                    if (!std::isfinite(gd))
                        return false;
                    val = gd;
                    return true;
                };
                double gd_p = 0.0, gd_m = 0.0;
                const bool ok_p = probe_gdot(+1.0, gd_p);
                const bool ok_m = probe_gdot(-1.0, gd_m);
                const double ag = std::fabs(gdot.value);
                if ((ok_p &&
                     (gd_p * gdot.value <= 0.0 || std::fabs(gd_p - gdot.value) >= 0.5 * ag)) ||
                    (ok_m &&
                     (gd_m * gdot.value <= 0.0 || std::fabs(gd_m - gdot.value) >= 0.5 * ag))) {
                    near_graze = true;
                }
            }
        }
    }

    out.grazing = near_graze;
    for (int j = 0; j < nc; ++j) {
        const double *sj = s_before.data() + static_cast<std::size_t>(j) * n;
        const crossing::Sum num =
            sparse_dot_plus(out.sp, out.gx, sj, gp[static_cast<std::size_t>(j)]);
        if (near_graze) {
            if (num.terms > 0)
                out.tau[static_cast<std::size_t>(j)] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        const double tv = -num.value / gdot.value;
        out.tau[static_cast<std::size_t>(j)] =
            std::isfinite(tv) ? tv : std::numeric_limits<double>::quiet_NaN();
    }
    return out;
}

double tau_of_crossings(const std::vector<HeldFlip> &scheduled,
                        const std::map<int, RootTauInfo> &hit_taus, int j, bool &ambiguous) {
    ambiguous = false;
    std::optional<double> common;
    const auto note = [&](double tau) {
        if (!common.has_value())
            common = tau;
        else if (!taus_agree(*common, tau))
            ambiguous = true;
    };
    for (const HeldFlip &fl : scheduled)
        if (fl.in_rhs)
            note(flip_rate_for_col(fl, j));
    for (const auto &[surf, rti] : hit_taus)
        if (!rti.grazing_near_miss)
            note(rti.tau[static_cast<std::size_t>(j)]);
    return common.value_or(0.0);
}

void check_moved_surfaces(Integrator &integ, Host &host, const HeldPlan &plan, double t,
                          double t_span, const double *x, const RootSettleInfo &info,
                          const std::map<int, RootTauInfo> &hit_taus,
                          const std::vector<double> &s_before, const std::vector<double> &f_before,
                          const std::vector<double> &f_before_scale,
                          const std::vector<std::size_t> &f_before_terms,
                          const std::function<double(int, bool &)> &driving_tau,
                          std::vector<int> &at_a_tie) {
    const auto tie = [&](int j) {
        if (std::find(at_a_tie.begin(), at_a_tie.end(), j) == at_a_tie.end())
            at_a_tie.push_back(j);
    };
    for (const int r : info.moved_off) {
        const auto hit = hit_taus.find(r);
        if (hit == hit_taus.end() || !hit->second.has_rhs_jump)
            continue;
        for (int j = 0; j < integ.columns(); ++j) {
            bool ambiguous = false;
            driving_tau(j, ambiguous);
            if (ambiguous)
                tie(j);
        }
    }
    for (const int r : info.moved_onto) {
        const RootTauInfo rti =
            compute_root_tau(integ, host, plan, r, /*grazing_near_miss=*/false, t, t_span, x,
                             s_before, f_before, f_before_scale, f_before_terms);
        if (!rti.has_rhs_jump)
            continue;
        for (int j = 0; j < integ.columns(); ++j) {
            const double tau = rti.tau[static_cast<std::size_t>(j)];
            bool ambiguous = false;
            const double driving = driving_tau(j, ambiguous);
            // The two are read where the run stands, a few roundings off the
            // boundary, so they agree to that and not to the bit.
            const double off =
                host.columns().event_jump_rel_tol() * (std::fabs(tau) + std::fabs(driving));
            if (rti.grazing ? !std::isfinite(tau) : !(std::fabs(tau - driving) <= off))
                tie(j);
        }
    }
}

void check_d15_pair(Integrator &integ, Host &host, const HeldPlan &plan, double t, const double *x,
                    const std::vector<HeldFlip> &cur_orig, const std::vector<HeldFlip> &cur_new,
                    const std::vector<int> &cur_surfaces, const std::vector<HeldFlip> &nbr_orig,
                    const std::vector<HeldFlip> &nbr_new, const std::vector<int> &nbr_surfaces,
                    std::vector<int> &at_a_tie) {
    const int n = integ.size();
    const int nc = integ.columns();
    if (cur_new.empty() || nbr_new.empty() || nc == 0)
        return;
    // Skip if two groups touch overlapping slots (same switch crossing again).
    std::unordered_set<int> cur_slots;
    bool cur_has_rhs = false;
    for (const HeldFlip &fl : cur_new) {
        cur_slots.insert(fl.slot);
        if (fl.in_rhs)
            cur_has_rhs = true;
    }
    bool nbr_has_rhs = false;
    for (const HeldFlip &fl : nbr_new) {
        if (cur_slots.count(fl.slot))
            return;
        if (fl.in_rhs)
            nbr_has_rhs = true;
    }
    if (!cur_has_rhs || !nbr_has_rhs)
        return;

    // Check if any column separates ANY in-RHS flip in `cur_new` from ANY
    // in-RHS flip in `nbr_new` (handling multi-flip stops and bends alike).
    std::vector<int> sep_cols;
    for (int j = 0; j < nc; ++j) {
        bool separates = false;
        for (const HeldFlip &fa : cur_new) {
            if (!fa.in_rhs)
                continue;
            const double tc = flip_rate_for_col(fa, j);
            for (const HeldFlip &fb : nbr_new) {
                if (!fb.in_rhs)
                    continue;
                const double tn = flip_rate_for_col(fb, j);
                if (!taus_agree(tc, tn)) {
                    separates = true;
                    break;
                }
            }
            if (separates)
                break;
        }
        if (separates)
            sep_cols.push_back(j);
    }
    if (sep_cols.empty())
        return;

    // Snapshot active branches of all probed slots before the 4-corner probe so
    // restoration is exact even if an intervening flip touched a neighbor slot.
    std::vector<HeldFlip> snap_nbr;
    snap_nbr.reserve(nbr_new.size());
    for (const HeldFlip &fl : nbr_new) {
        HeldFlip sf = fl;
        sf.value = host.branch(fl.slot);
        snap_nbr.push_back(std::move(sf));
    }
    std::vector<HeldFlip> snap_cur;
    snap_cur.reserve(cur_new.size());
    for (const HeldFlip &fl : cur_new) {
        HeldFlip sf = fl;
        sf.value = host.branch(fl.slot);
        snap_cur.push_back(std::move(sf));
    }

    // Evaluate all 4 corners (00, 10, 01, 11) of (cur, nbr) at (t, x), then
    // restore the exact snapshot (restoring cur last so host's recent-flip
    // witness stays on cur).
    auto eval_corner = [&](const std::vector<HeldFlip> &a, const std::vector<HeldFlip> &b,
                           std::vector<double> &fout) {
        host.flip(a);
        host.flip(b);
        bool dep_rhs = false;
        host.update_dependents(t, x, dep_rhs);
        integ.parameters_changed();
        fout.assign(static_cast<std::size_t>(n), 0.0);
        integ.flows(t, x, fout.data());
    };
    std::vector<double> f00, f10, f01, f11;
    eval_corner(cur_orig, nbr_orig, f00);
    eval_corner(cur_new, nbr_orig, f10);
    eval_corner(cur_orig, nbr_new, f01);
    eval_corner(cur_new, nbr_new, f11);
    host.flip(snap_nbr);
    host.flip(snap_cur);
    bool dep_rhs = false;
    host.update_dependents(t, x, dep_rhs);
    integ.parameters_changed();

    // 1. Check direct coupling: does flipping nbr change gdot of cur_surfaces,
    //    or does flipping cur change gdot of nbr_surfaces?
    auto flow_changes_surface = [&](const std::vector<int> &surfs, const std::vector<double> &fa,
                                    const std::vector<double> &fb) -> bool {
        for (int r : surfs) {
            if (r < 0 || static_cast<std::size_t>(r) >= plan.roots.size())
                continue;
            std::vector<int> sp;
            std::vector<double> gx;
            double gt = 0.0;
            host.eval_root_grad(r, t, x, sp, gx, gt);
            crossing::Sum diff;
            for (std::size_t k = 0; k < sp.size(); ++k) {
                const auto si = static_cast<std::size_t>(sp[k]);
                const double ta = gx[k] * fa[si];
                const double tb = gx[k] * fb[si];
                diff.value += tb - ta;
                diff.scale += std::fabs(ta) + std::fabs(tb);
                if (ta != 0.0)
                    ++diff.terms;
                if (tb != 0.0)
                    ++diff.terms;
            }
            if (!crossing::zero_to_within_rounding(diff))
                return true;
        }
        return false;
    };

    const bool coupled = flow_changes_surface(cur_surfaces, f00, f01) ||
                         flow_changes_surface(nbr_surfaces, f00, f10);

    // 2. Check non-commutativity in f: (f00 - f10 - f01 + f11) != 0.
    bool non_commuting = coupled;
    if (!non_commuting) {
        for (int i = 0; i < n; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            if (!std::isfinite(f00[ui]) || !std::isfinite(f10[ui]) || !std::isfinite(f01[ui]) ||
                !std::isfinite(f11[ui])) {
                non_commuting = true;
                break;
            }
            crossing::Sum c;
            c.value = (f00[ui] - f10[ui]) - (f01[ui] - f11[ui]);
            c.scale =
                std::fabs(f00[ui]) + std::fabs(f10[ui]) + std::fabs(f01[ui]) + std::fabs(f11[ui]);
            c.terms = (f00[ui] != 0.0 ? 1 : 0) + (f10[ui] != 0.0 ? 1 : 0) +
                      (f01[ui] != 0.0 ? 1 : 0) + (f11[ui] != 0.0 ? 1 : 0);
            if (!crossing::zero_to_within_rounding(c)) {
                non_commuting = true;
                break;
            }
        }
    }
    if (non_commuting) {
        for (int j : sep_cols) {
            if (std::find(at_a_tie.begin(), at_a_tie.end(), j) == at_a_tie.end())
                at_a_tie.push_back(j);
        }
    }
}

} // namespace bngsim::held
