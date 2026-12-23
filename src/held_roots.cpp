// The held engine's roots: see held_roots.hpp.

#include "held_roots.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bngsim {

// ─── The held engine (issue #2052): what both its runs share ────────────────

// Sets the slots `flips` names in `branches`, and the model's slots to them.
void set_held_branches(NetworkModel &model, std::vector<double> &branches,
                       const std::vector<HeldFlip> &flips) {
    for (const HeldFlip &fl : flips) {
        if (fl.slot < 0 || fl.slot >= static_cast<int>(branches.size()))
            throw std::invalid_argument("run_held: the plan flips slot " + std::to_string(fl.slot) +
                                        " of " + std::to_string(branches.size()));
        branches[static_cast<std::size_t>(fl.slot)] = fl.value;
    }
    model.set_branch_values(branches);
}

double held_branch(const std::vector<double> &branches, int slot) {
    if (slot < 0 || slot >= static_cast<int>(branches.size()))
        throw std::invalid_argument("run_held: the plan flips slot " + std::to_string(slot) +
                                    " of " + std::to_string(branches.size()));
    return branches[static_cast<std::size_t>(slot)];
}

// The comment from PR #2302 on issue #2052: a right-hand side that is not
// finite on the branches just set is refused by name, never handed to CVODES,
// whose account of it names neither the switch nor the species. So are the
// columns' (`fs`, column-major, one per name in `columns`; null where the run
// has none or the integrator gave none). With `leaving`, `f` is on the
// branches an instant leaves, `flipped` at their values before it, which the
// columns' jump there reads.
void require_finite_on_branches(const NetworkModel &model, const std::vector<HeldFlip> *flipped,
                                double t, const double *x, const double *f, const double *fs,
                                const std::vector<std::string> &columns, bool leaving) {
    const auto n = static_cast<std::size_t>(model.n_species());
    std::size_t bad = n;
    for (std::size_t i = 0; i < n && bad == n; ++i)
        if (!std::isfinite(f[i]) || !std::isfinite(x[i]))
            bad = i;
    std::size_t bad_col = columns.size();
    if (bad == n && fs != nullptr) {
        for (std::size_t j = 0; j < columns.size() && bad_col == columns.size(); ++j)
            for (std::size_t i = 0; i < n; ++i)
                if (!std::isfinite(fs[j * n + i])) {
                    bad_col = j;
                    bad = i;
                    break;
                }
    }
    if (bad == n)
        return;
    const auto &names = model.species_names();
    std::ostringstream msg;
    msg << std::setprecision(17) << "The right-hand side ";
    if (bad_col < columns.size())
        msg << "of the sensitivity column for " << columns[bad_col] << " ";
    msg << "is not finite at t = " << t << " on the branches ";
    if (leaving) {
        msg << "the model leaves there (";
        for (std::size_t k = 0; k < flipped->size(); ++k)
            msg << (k > 0 ? ", " : "") << "branch slot " << (*flipped)[k].slot << " = "
                << (*flipped)[k].value;
        msg << ")";
    } else if (flipped == nullptr || flipped->empty()) {
        // Python names the slots and the values the run starts on
        // (bngsim._held_engine).
        msg << "the run starts on";
    } else {
        // Python names each slot's switch (bngsim._held_engine).
        msg << "set there (";
        for (std::size_t k = 0; k < flipped->size(); ++k)
            msg << (k > 0 ? ", " : "") << "branch slot " << (*flipped)[k].slot << " = "
                << (*flipped)[k].value;
        msg << ")";
    }
    if (bad_col < columns.size()) {
        msg << ": its row for " << names[bad] << " is " << fs[bad_col * n + bad] << " at "
            << names[bad] << " = " << x[bad]
            << ". The held engine refuses it rather than hand it to the integrator: the branch "
               "the model takes there has no finite derivative at this state.";
    } else if (leaving) {
        msg << ": d[" << names[bad] << "]/dt = " << f[bad] << " at " << names[bad] << " = "
            << x[bad]
            << ". The held engine refuses it rather than jump the sensitivity columns from it: "
               "the branch the model leaves there cannot be evaluated at this state.";
    } else {
        msg << ": d[" << names[bad] << "]/dt = " << f[bad] << " at " << names[bad] << " = "
            << x[bad]
            << ". The held engine refuses it rather than hand it to the integrator: the branch "
               "the model takes there cannot be evaluated at this state.";
    }
    throw SolverFailure(msg.str(), "branch_not_finite");
}

int cvode_held_root_fn(sunrealtype t, N_Vector y, sunrealtype *gout, void *user_data) {
    return guard_cvode_callback(user_data, [&] {
        auto *data = static_cast<CvodeUserData *>(user_data);
        data->held_roots->eval_all_cvode(*data->model, static_cast<double>(t),
                                         N_VGetArrayPointer(y), gout);
        return 0;
    });
}

// Checks whether a non-finite RHS at (t, x) with branch vector `branches` is
// caused by a D8-refused branch (contract D8, PR #2302 accurate switch naming,
// and comment 5 MODEL0478740924 exp-pole overflow). Throws SolverFailure with
// flag "branch_not_finite" naming the offending branch slot if identified.
void maybe_refuse_d8_branch(NetworkModel &model, const HeldRootRuntime *rt,
                            const std::vector<double> &branches, double t, const double *x) {
    if (rt == nullptr || rt->plan == nullptr || branches.empty())
        return;
    const int n = model.n_species();
    std::vector<double> f(static_cast<std::size_t>(n), 0.0);
    model.compute_derivs(t, x, f.data());
    std::size_t bad = static_cast<std::size_t>(n);
    for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
        if (!std::isfinite(f[i])) {
            bad = i;
            break;
        }
    }
    if (bad == static_cast<std::size_t>(n))
        return;

    auto flip_clears = [&](int slot, double alt_val) -> bool {
        if (slot < 0 || slot >= static_cast<int>(branches.size()))
            return false;
        std::vector<double> trial = branches;
        trial[static_cast<std::size_t>(slot)] = alt_val;
        model.set_branch_values(trial);
        std::vector<double> ft(static_cast<std::size_t>(n), 0.0);
        model.compute_derivs(t, x, ft.data());
        model.set_branch_values(branches);
        return std::all_of(ft.begin(), ft.end(), [](double v) { return std::isfinite(v); });
    };

    // 1. Check declared D8 refusals first, isolating the actual culprit slot.
    model.set_current_time(t);
    model.update_observables(x);
    model.evaluate_functions(t);
    auto &eval = model.evaluator();
    std::vector<std::size_t> matched;
    std::vector<double> matched_g;
    for (std::size_t idx = 0; idx < rt->plan->refusals.size(); ++idx) {
        const HeldRefusal &ref = rt->plan->refusals[idx];
        const int side = branches[static_cast<std::size_t>(ref.slot)] != 0.0 ? 0 : 1;
        if (side != ref.side)
            continue;
        const double g = eval.evaluate(rt->refusal_residual_ids[idx]);
        bool hit = false;
        if (ref.on_surface) {
            hit = (side == 0 && g <= 0.0) || (side == 1 && g >= 0.0);
        } else if (side == 0) {
            hit = ref.holds == HeldHolds::Gt ? (g <= 0.0) : (g < 0.0);
        } else {
            hit = ref.holds == HeldHolds::Gt ? (g > 0.0) : (g >= 0.0);
        }
        if (hit) {
            matched.push_back(idx);
            matched_g.push_back(g);
        }
    }
    if (!matched.empty()) {
        std::size_t pick = 0;
        for (std::size_t m = 0; m < matched.size(); ++m) {
            const int sl_idx = rt->plan->refusals[matched[m]].slot;
            const double alt = branches[static_cast<std::size_t>(sl_idx)] != 0.0 ? 0.0 : 1.0;
            if (flip_clears(sl_idx, alt)) {
                pick = m;
                break;
            }
        }
        const HeldRefusal &ref = rt->plan->refusals[matched[pick]];
        const double g = matched_g[pick];
        std::ostringstream msg;
        msg << std::setprecision(17) << "The branch of '" << ref.owner << "' that branch slot "
            << ref.slot << " = " << branches[static_cast<std::size_t>(ref.slot)] << " holds";
        if (ref.on_surface) {
            msg << " is not finite on its surface, where '" << ref.op_text
                << "' is not a number, and the state at t = " << t
                << " is on or past that surface (residual " << g << ").";
        } else {
            msg << " is read on its surface while the state is past it, and is not finite there "
                   "either: '"
                << ref.op_text << "' is not a number at t = " << t << " (residual " << g << ").";
        }
        throw SolverFailure(msg.str(), "branch_not_finite");
    }

    // 2. Unmarked overflow past a surface (e.g. MODEL0478740924's exp(pole), #2055 comment 5):
    //    test any rooted slot whose residual is on/past its held side.
    for (std::size_t r = 0; r < rt->plan->roots.size(); ++r) {
        const HeldRoot &root = rt->plan->roots[r];
        if (root.surface_kind != HeldSurfaceKind::Zero)
            continue;
        model.set_current_time(t);
        model.update_observables(x);
        model.evaluate_functions(t);
        const double g = eval.evaluate(rt->roots[r].residual_id);
        for (const HeldRootSlot &sl : root.slots) {
            const double bv = branches[static_cast<std::size_t>(sl.slot)];
            const double gs = static_cast<double>(sl.sign) * g;
            bool past_or_on = false;
            double alt = 0.0;
            switch (sl.holds) {
            case HeldHolds::Gt:
            case HeldHolds::Ge:
                past_or_on = (bv != 0.0 && gs <= 0.0) || (bv == 0.0 && gs >= 0.0);
                alt = bv != 0.0 ? 0.0 : 1.0;
                break;
            case HeldHolds::Eq:
                past_or_on = (bv != 0.0 && gs != 0.0) || (bv == 0.0 && gs == 0.0);
                alt = bv != 0.0 ? 0.0 : 1.0;
                break;
            case HeldHolds::Ne:
                past_or_on = (bv != 0.0 && gs == 0.0) || (bv == 0.0 && gs != 0.0);
                alt = bv != 0.0 ? 0.0 : 1.0;
                break;
            case HeldHolds::Sgn:
                past_or_on = (bv > 0.0 && gs <= 0.0) || (bv < 0.0 && gs >= 0.0);
                alt = bv > 0.0 ? -1.0 : 1.0;
                break;
            }
            if (past_or_on && flip_clears(sl.slot, alt)) {
                std::ostringstream msg;
                msg << std::setprecision(17) << "The right-hand side is not finite at t = " << t
                    << " on branch slot " << sl.slot << " = " << bv << ": d["
                    << model.species_names()[bad] << "]/dt = " << f[bad] << " at "
                    << model.species_names()[bad] << " = " << x[bad] << " (residual " << g
                    << "). The held engine refuses it rather than step past its surface.";
                throw SolverFailure(msg.str(), "branch_not_finite");
            }
        }
    }
}

// Contract D8: before flipping at a scheduled instant, check whether any
// departing branch has an `on_surface` D8 refusal (e.g. `log(X)` as counter
// clock `X` reaches 0). Uses the instant's exact clock values when listed.
void check_departing_instant_d8(NetworkModel &model, const HeldRootRuntime *rt,
                                const std::vector<double> &branches, double t, const double *x,
                                const HeldInstant &instant) {
    if (rt == nullptr || rt->plan == nullptr || rt->plan->refusals.empty())
        return;
    bool any_leaving = false;
    for (const HeldRefusal &ref : rt->plan->refusals) {
        if (!ref.on_surface)
            continue;
        if (ref.slot < 0 || ref.slot >= static_cast<int>(branches.size()))
            continue;
        const int cur_side = branches[static_cast<std::size_t>(ref.slot)] != 0.0 ? 0 : 1;
        if (cur_side != ref.side)
            continue;
        for (const HeldFlip &fl : instant.flips) {
            if (fl.slot == ref.slot) {
                const int new_side = fl.value != 0.0 ? 0 : 1;
                if (new_side != ref.side) {
                    any_leaving = true;
                    break;
                }
            }
        }
        if (any_leaving)
            break;
    }
    if (!any_leaving)
        return;
    maybe_refuse_d8_branch(model, rt, branches, t, x);
    if (!instant.clocks.empty() && instant.clocks.size() == instant.clock_values.size()) {
        const int n = model.n_species();
        std::vector<double> x_on(x, x + n);
        for (std::size_t j = 0; j < instant.clocks.size(); ++j) {
            const int ci = instant.clocks[j];
            if (ci >= 0 && ci < n)
                x_on[static_cast<std::size_t>(ci)] = instant.clock_values[j];
        }
        maybe_refuse_d8_branch(model, rt, branches, t, x_on.data());
    }
}

// ── What the held host reads of a rooted surface (#2055) ───────────────────

double held_eval_root(NetworkModel &model, const HeldRootRuntime *roots, int r, double t,
                      const double *x) {
    model.set_current_time(t);
    model.update_observables(x);
    if (roots->any_reads_functions)
        model.evaluate_functions(t, /*with_deferred=*/false);
    if (model.uses_rateof()) {
        model.refresh_rateof_derivs(t, x);
        model.evaluate_functions(t, /*with_deferred=*/false);
    }
    return model.evaluator().evaluate(roots->roots[static_cast<std::size_t>(r)].residual_id);
}

void held_eval_roots(NetworkModel &model, const HeldRootRuntime *roots, double t, const double *x,
                     std::vector<double> &u) {
    const std::size_t nr = roots == nullptr ? 0 : roots->roots.size();
    u.resize(nr);
    if (nr == 0)
        return;
    model.set_current_time(t);
    model.update_observables(x);
    if (roots->any_reads_functions)
        model.evaluate_functions(t, /*with_deferred=*/false);
    if (model.uses_rateof()) {
        model.refresh_rateof_derivs(t, x);
        model.evaluate_functions(t, /*with_deferred=*/false);
    }
    for (std::size_t r = 0; r < nr; ++r)
        u[r] = model.evaluator().evaluate(roots->roots[r].residual_id);
}

void held_eval_root_grad(NetworkModel &model, const HeldRootRuntime *roots, int r, double t,
                         const double *x, std::vector<int> &species, std::vector<double> &gx,
                         double &gt, bool evaluated) {
    const HeldRoot &root = roots->plan->roots[static_cast<std::size_t>(r)];
    const auto &re = roots->roots[static_cast<std::size_t>(r)];
    if (!root.grad_complete) {
        // Central-difference fallback for residuals with symbols without
        // symbolic partials (e.g. SBML `rateOf(S)` or `tgamma(X)`).
        const int n = model.n_species();
        std::vector<double> xp(x, x + n);
        species.clear();
        gx.clear();
        for (int i = 0; i < n; ++i) {
            const double x0 = x[i];
            const double h = 1e-7 * std::max(1.0, std::fabs(x0));
            xp[static_cast<std::size_t>(i)] = x0 + h;
            const double g_hi = held_eval_root(model, roots, r, t, xp.data());
            xp[static_cast<std::size_t>(i)] = x0 - h;
            const double g_lo = held_eval_root(model, roots, r, t, xp.data());
            xp[static_cast<std::size_t>(i)] = x0;
            const double d = (g_hi - g_lo) / (2.0 * h);
            if (std::isfinite(d) && d != 0.0) {
                species.push_back(i);
                gx.push_back(d);
            }
        }
        const double ht = 1e-7 * std::max(1.0, std::fabs(t));
        const double gt_hi = held_eval_root(model, roots, r, t + ht, x);
        const double gt_lo = held_eval_root(model, roots, r, t - ht, x);
        const double dt = (gt_hi - gt_lo) / (2.0 * ht);
        gt = std::isfinite(dt) ? dt : 0.0;
        held_eval_root(model, roots, r, t, x);
        return;
    }
    if (!evaluated) {
        model.set_current_time(t);
        model.update_observables(x);
        model.evaluate_functions(t, /*with_deferred=*/false);
        if (model.uses_rateof()) {
            model.refresh_rateof_derivs(t, x);
            model.evaluate_functions(t, /*with_deferred=*/false);
        }
    }
    auto &eval = model.evaluator();
    species.resize(root.gx.size());
    gx.resize(root.gx.size());
    for (std::size_t k = 0; k < root.gx.size(); ++k) {
        species[k] = root.gx[k].species;
        gx[k] = eval.evaluate(re.gx_ids[k]);
    }
    gt = re.gt_id >= 0 ? eval.evaluate(re.gt_id) : 0.0;
}

double held_eval_roundn_scale(NetworkModel &model, const HeldRootRuntime *roots, int r,
                              int slot_idx, double t, const double *x) {
    const auto &re = roots->roots[static_cast<std::size_t>(r)];
    if (slot_idx < 0 || static_cast<std::size_t>(slot_idx) >= re.roundn_scale_ids.size())
        return 1.0;
    const int id = re.roundn_scale_ids[static_cast<std::size_t>(slot_idx)];
    if (id < 0)
        return 1.0;
    model.set_current_time(t);
    model.update_observables(x);
    model.evaluate_functions(t, /*with_deferred=*/false);
    return model.evaluator().evaluate(id);
}

bool held_update_dependents(NetworkModel &model, const HeldRootRuntime *roots,
                            std::vector<double> &branches, double t, const double *x,
                            bool &rhs_changed) {
    rhs_changed = false;
    if (roots == nullptr || roots->plan->dependents.empty())
        return false;
    model.set_current_time(t);
    model.update_observables(x);
    model.evaluate_functions(t);
    auto &eval = model.evaluator();
    const std::size_t nd = roots->plan->dependents.size();
    bool any = false;
    for (std::size_t pass = 0; pass < nd; ++pass) {
        bool pass_changed = false;
        for (std::size_t k = 0; k < nd; ++k) {
            const HeldDependent &dep = roots->plan->dependents[k];
            const double val = eval.evaluate(roots->dep_probe_ids[k]);
            double &cur = branches[static_cast<std::size_t>(dep.slot)];
            if (!(val == cur || (std::isnan(val) && std::isnan(cur)))) {
                cur = val;
                any = true;
                pass_changed = true;
                if (dep.in_rhs)
                    rhs_changed = true;
                model.set_branch_values(branches);
                model.evaluate_functions(t);
            }
        }
        if (!pass_changed)
            break;
    }
    return any;
}

void held_check_departing_refusals(NetworkModel &model, const HeldRootRuntime *roots,
                                   const std::vector<double> &branches, double t, const double *x,
                                   const std::vector<RootHit> &hits) {
    if (roots == nullptr || roots->plan == nullptr || roots->plan->refusals.empty() || hits.empty())
        return;
    const int n = model.n_species();
    std::vector<int> sp;
    std::vector<double> gx;
    double gt = 0.0;
    std::vector<double> x_proj(x, x + n);

    for (const RootHit &h : hits) {
        if (h.grazing_near_miss)
            continue;
        if (h.surface < 0 || static_cast<std::size_t>(h.surface) >= roots->plan->roots.size())
            continue;
        const HeldRoot &root = roots->plan->roots[static_cast<std::size_t>(h.surface)];
        for (const HeldRefusal &ref : roots->plan->refusals) {
            if (!ref.on_surface)
                continue;
            bool matched = false;
            for (const HeldRootSlot &sl : root.slots) {
                if (sl.switch_id == ref.switch_id) {
                    matched = true;
                    break;
                }
            }
            if (!matched)
                continue;
            const int cur_side = branches[static_cast<std::size_t>(ref.slot)] != 0.0 ? 0 : 1;
            if (cur_side != ref.side)
                continue;
            maybe_refuse_d8_branch(model, roots, branches, t, x);
            const double g = held_eval_root(model, roots, h.surface, t, x);
            if (!std::isfinite(g))
                continue;
            held_eval_root_grad(model, roots, h.surface, t, x, sp, gx, gt);
            double norm2 = 0.0;
            for (double v : gx)
                norm2 += v * v;
            double t_test = t;
            std::copy(x, x + n, x_proj.begin());
            if (norm2 > 0.0) {
                const double step = g / norm2;
                for (std::size_t k = 0; k < sp.size(); ++k)
                    x_proj[static_cast<std::size_t>(sp[k])] -= step * gx[k];
                const double g2 = held_eval_root(model, roots, h.surface, t_test, x_proj.data());
                if (std::isfinite(g2) && g2 != 0.0 &&
                    ((g > 0.0 && g2 > 0.0) || (g < 0.0 && g2 < 0.0))) {
                    const double step2 = 2.0 * g2 / norm2;
                    for (std::size_t k = 0; k < sp.size(); ++k)
                        x_proj[static_cast<std::size_t>(sp[k])] -= step2 * gx[k];
                }
            } else if (gt != 0.0) {
                t_test = t - g / gt;
            }
            maybe_refuse_d8_branch(model, roots, branches, t_test, x_proj.data());
        }
    }
}

// The side of `root`'s surface the run is on, +1 where its residual is positive,
// by the branches held; 0 for an equality, which has one branch on both sides.
int held_branch_side(const HeldRoot &root, const std::vector<double> &branches) {
    for (const HeldRootSlot &sl : root.slots)
        if (sl.holds != HeldHolds::Eq && sl.holds != HeldHolds::Ne)
            return branches[static_cast<std::size_t>(sl.slot)] > 0.0 ? sl.sign : -sl.sign;
    return 0;
}

// Whether the model says which side of `root`'s surface a state within the run's
// `band` of it is on, although its own side's flow moves it by less than the
// band over `horizon`. `side` is its own (held_branch_side), and `speed_own` and
// `speed_far` are the residual's speeds with the switch on that side's branch and
// on the other, of which `speed_t` is the surface's own, in time. Two flows settle
// it:
//
//   - the far side's, where it pushes the state back onto the surface, since a
//     state that rounding puts across then comes back. One that carries the
//     state further away settles nothing (a latch, whose rate law turns on past
//     its threshold): the run stayed on a branch the model never takes, up to
//     86% off with no error (issue #1451's twins);
//   - its own side's, where it still carries the state towards the surface by
//     more than one tolerance over the horizon: a slow crossing, not a rest
//     (issue #1991). Only where the surface stands still in time: one that
//     moves, as `x > 50 + sin(t)`, may come near the state now and be back
//     before it gets there. A threshold that is itself a species is not seen to
//     move: one that swings by less than the tolerance can still mislead this.
//
// An equality has one branch on both sides of its surface, so there any speed on
// the far branch settles it.
bool held_side_is_settled(int side, double speed_own, double speed_far, double speed_t, double band,
                          double horizon) {
    if (side == 0)
        return std::fabs(speed_far) * horizon > band;
    return side * speed_far * horizon > band ||
           (speed_t == 0.0 && -side * speed_own * horizon > band / held::kHeldRestBand);
}

void held_check_rest(NetworkModel &model, const HeldRootRuntime *roots,
                     std::vector<double> &branches, std::vector<char> &rest_arrived, double rtol,
                     double atol, const std::vector<double> &atol_v, double t, double t_prev,
                     double t_end, const double *x, bool from_root) {
    if (roots == nullptr || roots->plan->roots.empty())
        return;
    const std::size_t nr = roots->plan->roots.size();
    if (rest_arrived.size() != nr)
        rest_arrived.assign(nr, 0);
    const double horizon = t_end - t_prev;
    const int n = model.n_species();
    std::vector<int> sp;
    std::vector<double> gx;
    double gt = 0.0;
    std::vector<double> f_cur(static_cast<std::size_t>(n));
    std::vector<double> f_other(static_cast<std::size_t>(n));
    std::vector<double> f_later(static_cast<std::size_t>(n));

    for (std::size_t r = 0; r < nr; ++r) {
        const HeldRoot &root = roots->plan->roots[r];
        if (!root.reads_state || !root.has_jump || root.surface_kind != HeldSurfaceKind::Zero)
            continue;
        const double g = held_eval_root(model, roots, static_cast<int>(r), t, x);
        if (!std::isfinite(g))
            continue;
        if (rest_arrived[r] == 0 && g == 0.0)
            continue; // parked on surface since start, never left
        held_eval_root_grad(model, roots, static_cast<int>(r), t, x, sp, gx, gt);
        if (sp.empty())
            continue;
        double sum_sq = 0.0;
        for (std::size_t k = 0; k < sp.size(); ++k) {
            const int j = sp[k];
            const double atj = atol_v.empty() ? atol : atol_v[static_cast<std::size_t>(j)];
            const double unit = rtol * std::fabs(x[j]) + atj;
            const double c = std::fabs(gx[k]) * unit;
            sum_sq += c * c;
        }
        const double band =
            held::kHeldRestBand * std::sqrt(static_cast<double>(sp.size())) * std::sqrt(sum_sq);
        if (!(band > 0.0) || !std::isfinite(band))
            continue;
        if (std::fabs(g) > band) {
            rest_arrived[r] = 1;
            continue;
        }
        if (rest_arrived[r] == 0 || !(horizon > 0.0))
            continue;
        if (!from_root && g == 0.0)
            continue; // parked exactly on surface (G9), not rest

        model.compute_derivs(t, x, f_cur.data());
        auto gdot_of = [&](const std::vector<double> &fv, double gt_val) {
            double d = gt_val;
            for (std::size_t k = 0; k < sp.size(); ++k)
                d += gx[k] * fv[static_cast<std::size_t>(sp[k])];
            return d;
        };
        const double gdot_cur = gdot_of(f_cur, gt);
        // A state its own side carries off the surface did not get there by that
        // side's flow: rounding put it there, however fast the flow is.
        const int side = held_branch_side(root, branches);
        const bool put_there = from_root && side * g <= 0.0 && side * gdot_cur > 0.0;
        if (!put_there && std::fabs(gdot_cur) * horizon > band)
            continue;

        auto flip_root_slots = [&]() {
            for (const HeldRootSlot &sl : root.slots) {
                double &bv = branches[static_cast<std::size_t>(sl.slot)];
                bv = (sl.holds == HeldHolds::Sgn) ? (bv > 0.0 ? -1.0 : 1.0)
                                                  : (bv != 0.0 ? 0.0 : 1.0);
            }
        };
        std::vector<double> saved = branches;
        flip_root_slots();
        model.set_branch_values(branches);
        bool dummy_rhs = false;
        held_update_dependents(model, roots, branches, t, x, dummy_rhs);
        model.compute_derivs(t, x, f_other.data());
        branches = std::move(saved);
        model.set_branch_values(branches);

        const double gdot_other = gdot_of(f_other, gt);
        if (held_side_is_settled(side, gdot_cur, gdot_other, gt, band, horizon))
            continue;

        const double t_ahead = std::min(t_end, t + 0.1 * horizon);
        if (t_ahead > t && !put_there) {
            model.compute_derivs(t_ahead, x, f_later.data());
            std::vector<int> sp2;
            std::vector<double> gx2;
            double gt2 = 0.0;
            held_eval_root_grad(model, roots, static_cast<int>(r), t_ahead, x, sp2, gx2, gt2);
            double gdot_ahead = gt2;
            for (std::size_t k = 0; k < sp2.size(); ++k)
                gdot_ahead += gx2[k] * f_later[static_cast<std::size_t>(sp2[k])];
            if (std::fabs(gdot_ahead) * horizon > band)
                continue;
        }

        std::vector<double> f_on_cur = f_cur;
        std::vector<double> f_on_other = f_other;
        std::vector<double> f_2x_cur;
        std::vector<double> f_2x_other;
        std::vector<char> projected_ok(static_cast<std::size_t>(n), 0);
        double norm2 = 0.0;
        for (double v : gx)
            norm2 += v * v;
        if (norm2 > 0.0 && g != 0.0) {
            const double step = g / norm2;
            std::vector<double> x_on(x, x + n);
            for (std::size_t k = 0; k < sp.size(); ++k)
                x_on[static_cast<std::size_t>(sp[k])] -= step * gx[k];
            std::vector<double> fc_on(static_cast<std::size_t>(n));
            std::vector<double> fo_on(static_cast<std::size_t>(n));
            model.compute_derivs(t, x_on.data(), fc_on.data());
            std::vector<double> saved2 = branches;
            flip_root_slots();
            model.set_branch_values(branches);
            bool dummy2 = false;
            held_update_dependents(model, roots, branches, t, x_on.data(), dummy2);
            model.compute_derivs(t, x_on.data(), fo_on.data());
            branches = std::move(saved2);
            model.set_branch_values(branches);
            bool any_nonfinite_on = false;
            for (int i = 0; i < n; ++i) {
                const auto ui = static_cast<std::size_t>(i);
                if (std::isfinite(fc_on[ui]) && std::isfinite(fo_on[ui])) {
                    f_on_cur[ui] = fc_on[ui];
                    f_on_other[ui] = fo_on[ui];
                    projected_ok[ui] = 1;
                } else {
                    any_nonfinite_on = true;
                }
            }
            if (any_nonfinite_on) {
                std::vector<double> x_2x(x, x + n);
                for (std::size_t k = 0; k < sp.size(); ++k)
                    x_2x[static_cast<std::size_t>(sp[k])] += step * gx[k];
                f_2x_cur.resize(static_cast<std::size_t>(n));
                f_2x_other.resize(static_cast<std::size_t>(n));
                model.compute_derivs(t, x_2x.data(), f_2x_cur.data());
                std::vector<double> saved3 = branches;
                flip_root_slots();
                model.set_branch_values(branches);
                bool dummy3 = false;
                held_update_dependents(model, roots, branches, t, x_2x.data(), dummy3);
                model.compute_derivs(t, x_2x.data(), f_2x_other.data());
                branches = std::move(saved3);
                model.set_branch_values(branches);
            }
        }
        int jump_sp = -1;
        double jump_size = 0.0;
        for (int i = 0; i < n; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            if (!std::isfinite(f_on_cur[ui]) || !std::isfinite(f_on_other[ui]))
                continue;
            const double df = std::fabs(f_on_cur[ui] - f_on_other[ui]);
            if (!projected_ok[ui] && !f_2x_cur.empty() && std::isfinite(f_2x_cur[ui]) &&
                std::isfinite(f_2x_other[ui])) {
                const double df_2x = std::fabs(f_2x_cur[ui] - f_2x_other[ui]);
                if (!(std::fabs(df_2x - df) <= 0.5 * df))
                    continue;
            }
            const double ati = atol_v.empty() ? atol : atol_v[ui];
            const double unit = rtol * std::fabs(x[i]) + ati;
            if (df * horizon > unit && df > jump_size) {
                jump_sp = i;
                jump_size = df;
            }
        }
        if (jump_sp < 0)
            continue;

        std::ostringstream msg;
        msg << std::setprecision(17) << "At t=" << t
            << " the state has come to rest on the surface of a state-dependent "
            << "rate-law switch (residual '" << root.residual_expr << "' = " << g << ", within the "
            << band
            << " the run's tolerances leave it): neither side's flow carries it onto the "
               "surface by more than that before t="
            << t_end << ", and across the surface the rate law jumps by " << jump_size << " in d"
            << model.species_names()[static_cast<std::size_t>(jump_sp)]
            << "/dt. Which branch the run reads from here is set by rounding, not by the "
               "model, so bngsim refuses rather than return either.";
        throw std::runtime_error(msg.str());
    }
}

[[noreturn]] void held_throw_slide(double t, const std::vector<int> &slots) {
    std::ostringstream msg;
    msg << std::setprecision(17)
        << "switches='held' does not follow a sliding mode yet: at t = " << t
        << " both flows point into the surface of ";
    for (std::size_t k = 0; k < slots.size(); ++k)
        msg << (k > 0 ? ", " : "") << "branch slot " << slots[k];
    msg << ". Leave switches out until sliding mode support lands.";
    throw SolverFailure(msg.str(), "held_slide");
}

[[noreturn]] void held_throw_branch_not_unique(double t, const std::vector<int> &slots) {
    std::ostringstream msg;
    msg << std::setprecision(17) << "At t = " << t
        << " the joint classification of switches located together (";
    for (std::size_t k = 0; k < slots.size(); ++k)
        msg << (k > 0 ? ", " : "") << "branch slot " << slots[k];
    msg << ") has more than one valid leaving branch, and the condition as written holds on "
           "none of them (contract D16).";
    throw SolverFailure(msg.str(), "branch_not_unique");
}

double held_state_tol_g(double rtol, double atol, const std::vector<double> &atol_v,
                        const double *x, const std::vector<int> &species,
                        const std::vector<double> &gx) {
    double sum_sq = 0.0;
    for (std::size_t k = 0; k < species.size(); ++k) {
        const int j = species[k];
        const double atj = atol_v.empty() ? atol : atol_v[static_cast<std::size_t>(j)];
        const double unit = rtol * std::fabs(x[j]) + atj;
        const double c = std::fabs(gx[k]) * unit;
        sum_sq += c * c;
    }
    return std::sqrt(sum_sq);
}

double held_root_tol_g(const HeldRoot &root, double rtol, double atol,
                       const std::vector<double> &atol_v, const double *x,
                       const std::vector<int> &species, const std::vector<double> &gx) {
    if (!root.reads_state || species.empty())
        return 0.0;
    return held_state_tol_g(rtol, atol, atol_v, x, species, gx);
}

// The time a held run with roots to find sizes CVODE's first step after a
// restart for: `horizon`, its next scheduled stop or its end, and never a row
// before it, so the rows asked for do not move its steps (contract G6). Past
// refuse_a_restart_too_far's gate that step would lose the run: it is sized for
// `target`, the next row, as today's engine sizes its own, and refused where
// that is past the gate too.
double held_first_step_target(void *cvode_mem, NetworkModel &model, N_Vector y, double target,
                              double horizon, double rtol, double atol,
                              const std::vector<double> &atol_v) {
    if (!(scale_a_restart_overreaches(cvode_mem, model, y, horizon, rtol, atol, atol_v) > 0.0))
        return horizon;
    refuse_a_restart_too_far(cvode_mem, model, y, target, rtol, atol, atol_v);
    return target;
}

// Compiles a HeldPlan's rooted surfaces, dependents, refusals, and flow scales
// using Impl's cached ExprTk expression table, validating all indices upfront.
HeldRootRuntime CvodeSimulator::Impl::compile_held_roots(const HeldPlan &plan) {
    const int n_sp = model.n_species();
    const int n_br = static_cast<int>(plan.branches.size());
    auto check_slot = [&](int slot, const char *where) {
        if (slot < 0 || slot >= n_br)
            throw std::invalid_argument(std::string("run_held: ") + where + " slot " +
                                        std::to_string(slot) + " is out of range [0, " +
                                        std::to_string(n_br) + ")");
    };
    auto check_species = [&](int sp, const char *where) {
        if (sp < 0 || sp >= n_sp)
            throw std::invalid_argument(std::string("run_held: ") + where + " species " +
                                        std::to_string(sp) + " is out of range [0, " +
                                        std::to_string(n_sp) + ")");
    };

    HeldRootRuntime rt;
    rt.plan = &plan;
    rt.roots.reserve(plan.roots.size());
    for (std::size_t r = 0; r < plan.roots.size(); ++r) {
        const HeldRoot &root = plan.roots[r];
        if (root.slots.empty())
            throw std::invalid_argument("run_held: HeldRoot " + std::to_string(r) +
                                        " has no slots");
        HeldRootRuntime::RootEntry re;
        re.residual_id = compile_held_expr(root.residual_expr);
        re.gt_id =
            (!root.gt_expr.empty() && root.gt_expr != "0") ? compile_held_expr(root.gt_expr) : -1;
        re.gx_ids.reserve(root.gx.size());
        for (const HeldPartial &gp : root.gx) {
            check_species(gp.species, "HeldRoot.gx");
            re.gx_ids.push_back(compile_held_expr(gp.expr));
        }
        re.gp_ids.reserve(root.gp.size());
        for (const HeldParamPartial &pp : root.gp) {
            if (pp.column < 0)
                throw std::invalid_argument("run_held: HeldRoot.gp column " +
                                            std::to_string(pp.column) + " is negative");
            re.gp_ids.push_back(compile_held_expr(pp.expr));
        }
        re.roundn_scale_ids.reserve(root.slots.size());
        for (const HeldRootSlot &sl : root.slots) {
            check_slot(sl.slot, "HeldRootSlot");
            for (int sp : sl.affects)
                check_species(sp, "HeldRootSlot.affects");
            re.roundn_scale_ids.push_back(
                sl.roundn_scale_expr.empty() ? -1 : compile_held_expr(sl.roundn_scale_expr));
        }
        re.cvode_offset = rt.n_cvode_roots;
        re.n_cvode_slots = (root.surface_kind == HeldSurfaceKind::Zero) ? 1 : 2;
        rt.n_cvode_roots += re.n_cvode_slots;
        if (re.n_cvode_slots == 1) {
            rt.slot_to_surface.push_back(static_cast<int>(r));
            rt.slot_to_boundary.push_back(0);
            rt.slot_to_event_idx.push_back(-1);
            rt.slot_to_event_root.push_back(-1);
        } else {
            rt.slot_to_surface.push_back(static_cast<int>(r));
            rt.slot_to_boundary.push_back(-1);
            rt.slot_to_event_idx.push_back(-1);
            rt.slot_to_event_root.push_back(-1);
            rt.slot_to_surface.push_back(static_cast<int>(r));
            rt.slot_to_boundary.push_back(+1);
            rt.slot_to_event_idx.push_back(-1);
            rt.slot_to_event_root.push_back(-1);
        }
        if (root.reads_functions)
            rt.any_reads_functions = true;
        rt.roots.push_back(std::move(re));
    }
    const int n_ev = model.n_events();
    rt.event_roots.reserve(plan.event_roots.size());
    for (std::size_t k = 0; k < plan.event_roots.size(); ++k) {
        const HeldEventRoot &her = plan.event_roots[k];
        if (her.event_idx < 0 || her.event_idx >= n_ev)
            throw std::invalid_argument("run_held: HeldEventRoot event_idx " +
                                        std::to_string(her.event_idx) + " is out of range [0, " +
                                        std::to_string(n_ev) + ")");
        HeldRootRuntime::EventRootEntry er;
        er.event_idx = her.event_idx;
        er.has_residual = !her.residual_expr.empty();
        er.is_equality = her.is_equality;
        if (er.has_residual)
            er.residual_id = compile_held_expr(her.residual_expr);
        er.gt_id =
            (!her.gt_expr.empty() && her.gt_expr != "0") ? compile_held_expr(her.gt_expr) : -1;
        er.gx_ids.reserve(her.gx.size());
        for (const HeldPartial &gp : her.gx) {
            check_species(gp.species, "HeldEventRoot.gx");
            er.gx_ids.push_back(compile_held_expr(gp.expr));
        }
        er.gp_ids.reserve(her.gp.size());
        for (const HeldParamPartial &pp : her.gp) {
            if (pp.column < 0)
                throw std::invalid_argument("run_held: HeldEventRoot.gp column " +
                                            std::to_string(pp.column) + " is negative");
            er.gp_ids.push_back(compile_held_expr(pp.expr));
        }
        er.cvode_slot = rt.n_cvode_roots++;
        rt.slot_to_surface.push_back(-1);
        rt.slot_to_boundary.push_back(0);
        rt.slot_to_event_idx.push_back(her.event_idx);
        rt.slot_to_event_root.push_back(static_cast<int>(k));
        if (model.n_functions() > 0)
            rt.any_reads_functions = true;
        rt.event_roots.push_back(std::move(er));
    }
    rt.dep_probe_ids.reserve(plan.dependents.size());
    for (const HeldDependent &dep : plan.dependents) {
        check_slot(dep.slot, "HeldDependent");
        rt.dep_probe_ids.push_back(compile_held_expr(dep.probe_expr));
    }
    rt.refusal_residual_ids.reserve(plan.refusals.size());
    for (const HeldRefusal &ref : plan.refusals) {
        check_slot(ref.slot, "HeldRefusal");
        rt.refusal_residual_ids.push_back(compile_held_expr(ref.residual_expr));
    }
    rt.flow_scales.reserve(plan.flow_scales.size());
    for (const HeldPartial &fs : plan.flow_scales) {
        check_species(fs.species, "HeldPlan.flow_scales");
        rt.flow_scales.push_back({fs.species, compile_held_expr(fs.expr)});
    }
    return rt;
}

} // namespace bngsim
