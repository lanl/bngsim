// The held engine's roots: see held_roots.hpp.

#include "held_roots.hpp"

#include "held_comparisons.hpp"
#include "held_crossing_sides.hpp"
#include "held_screen.hpp"
#include "held_slides.hpp"
#include "held_surfaces.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <limits>
#include <numeric>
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
void require_finite_on_branches(NetworkModel &model, const std::vector<HeldFlip> *flipped, double t,
                                const double *x, const double *f, const double *fs,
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
        try {
            int n_laws = 0;
            msg << describe_nonfinite_laws(model, t, x, n_laws);
            if (n_laws > 0 && std::all_of(x, x + n, [](double v) { return std::isfinite(v); }))
                msg << outside_its_domain();
        } catch (const std::exception &) {
            // The refusal stands without them.
        }
    }
    throw SolverFailure(msg.str(), "branch_not_finite");
}

bool HeldRootRuntime::sliding() const { return slides != nullptr && slides->any(); }

bool HeldRootRuntime::slid_along(int surface) const { return sliding() && slides->on(surface); }

bool HeldRootRuntime::any_slid_trigger() const {
    return slides != nullptr && slides->triggers().any();
}

bool HeldRootRuntime::any_beside_a_surface() const {
    return any_slid_trigger() || (sides != nullptr && sides->any());
}

int HeldRootRuntime::trigger_beside_a_surface(int ei) const {
    HeldComparisons::Given given;
    if (slides != nullptr)
        given = slides->triggers().given(ei);
    if (sides != nullptr)
        sides->add_to(ei, given);
    return given.any()
               ? comparisons->expression(static_cast<std::size_t>(comparisons->root_of(ei)), given)
               : -1;
}

double HeldRootRuntime::event_value(const EventRootEntry &er, NetworkModel &model, double t) const {
    if (is_dormant(er.event_idx))
        return 1.0;
    if (is_held_at_the_start(er.event_idx) && t < start_hold_end)
        return -0.5;
    ExpressionEvaluator &eval = model.evaluator();
    const auto side_of = [&](int trigger) { return eval.evaluate(trigger) > 0.5 ? 0.5 : -0.5; };
    if (const double by = sides != nullptr ? sides->residual_moved_by(er.event_idx) : 0.0;
        by != 0.0)
        return eval.evaluate(er.residual_id) + by;
    if (const int beside = trigger_beside_a_surface(er.event_idx); beside >= 0)
        return side_of(beside);
    if (er.residual_id >= 0)
        return eval.evaluate(er.residual_id);
    return side_of(model.events()[static_cast<std::size_t>(er.event_idx)].trigger_expr_idx);
}

// A residual stays one, for the screen to find a pair of crossings by: its zero is moved to where
// the state is off the side it is kept on.
void HeldRootRuntime::keep_on_sides(NetworkModel &model, double *gout) const {
    ExpressionEvaluator &eval = model.evaluator();
    for (const std::size_t root : sides->roots()) {
        const EventRootEntry &er = event_roots[root];
        if (!is_its_residual(er))
            continue;
        if (const double by = sides->residual_moved_by(er.event_idx); by != 0.0)
            gout[er.cvode_slot] += by;
        else if (const int beside = trigger_beside_a_surface(er.event_idx); beside >= 0)
            gout[er.cvode_slot] = eval.evaluate(beside) > 0.5 ? 0.5 : -0.5;
    }
}

void HeldRootRuntime::read_slides(double t, const double *x, double *gout) const {
    slides->root_functions(t, x, gout);
}

int cvode_held_root_fn(sunrealtype t, N_Vector y, sunrealtype *gout, void *user_data) {
    return guard_cvode_callback(user_data, [&] {
        auto *data = static_cast<CvodeUserData *>(user_data);
        if (data->held_roots_as != nullptr) {
            std::copy(data->held_roots_as->begin(), data->held_roots_as->end(), gout);
            return 0;
        }
        data->held_roots->eval_all_cvode(*data->model, data->clock.time(static_cast<double>(t)),
                                         N_VGetArrayPointer(y), gout);
        return 0;
    });
}

namespace {

// A right-hand side that is not finite at (t, x) on `branches`, and which of them is why.
class BranchNotFinite {
  public:
    BranchNotFinite(NetworkModel &model, const HeldRootRuntime &rt,
                    const std::vector<double> &branches, double t, const double *x)
        : model_(model), rt_(rt), branches_(branches), t_(t), x_(x),
          f_(static_cast<std::size_t>(model.n_species()), 0.0) {
        model_.compute_derivs(t_, x_, f_.data());
        bad_ = static_cast<std::size_t>(
            std::find_if(f_.begin(), f_.end(), [](double v) { return !std::isfinite(v); }) -
            f_.begin());
    }

    // Whether every derivative is finite after all.
    bool none() const { return bad_ == f_.size(); }

    // Refuses the run for a branch the plan says is not finite (HeldPlan::refusals), where the
    // state is on or past its surface: the one whose other side is finite, where one is.
    void refuse_a_declared_branch() {
        read_model();
        const auto &refusals = rt_.plan->refusals;
        std::vector<std::pair<std::size_t, double>> met; // each with its residual
        for (std::size_t i = 0; i < refusals.size(); ++i) {
            const int side = held(refusals[i].slot) != 0.0 ? 0 : 1;
            if (side != refusals[i].side)
                continue;
            const double g = model_.evaluator().evaluate(rt_.refusal_residual_ids[i]);
            if (met_at(refusals[i], g))
                met.emplace_back(i, g);
        }
        if (met.empty())
            return;
        auto culprit = std::find_if(met.begin(), met.end(), [&](const auto &m) {
            const int slot = refusals[m.first].slot;
            return finite_on(slot, held(slot) != 0.0 ? 0.0 : 1.0);
        });
        if (culprit == met.end())
            culprit = met.begin();
        throw SolverFailure(declared(refusals[culprit->first], culprit->second),
                            "branch_not_finite");
    }

    // Refuses it for a rooted switch whose state is on or past its surface and whose other side
    // is finite: an overflow the plan does not name (MODEL0478740924's exp(pole), issue #2055).
    void refuse_a_branch_past_its_surface() {
        for (std::size_t r = 0; r < rt_.plan->roots.size(); ++r) {
            const HeldRoot &root = rt_.plan->roots[r];
            if (root.surface_kind != HeldSurfaceKind::Zero)
                continue;
            read_model();
            const double g = model_.evaluator().evaluate(rt_.roots[r].residual_id);
            for (const HeldRootSlot &sl : root.slots) {
                double other = 0.0;
                if (past_or_on(sl, static_cast<double>(sl.sign) * g, other) &&
                    finite_on(sl.slot, other))
                    throw SolverFailure(past_surface(sl, g), "branch_not_finite");
            }
        }
    }

  private:
    double held(int slot) const { return branches_[static_cast<std::size_t>(slot)]; }

    void read_model() {
        model_.set_current_time(t_);
        model_.update_observables(x_);
        model_.evaluate_functions(t_);
    }

    // Whether the derivatives are finite with `slot` at `value`.
    bool finite_on(int slot, double value) {
        if (slot < 0 || slot >= static_cast<int>(branches_.size()))
            return false;
        std::vector<double> trial = branches_;
        trial[static_cast<std::size_t>(slot)] = value;
        model_.set_branch_values(trial);
        std::vector<double> f(f_.size(), 0.0);
        model_.compute_derivs(t_, x_, f.data());
        model_.set_branch_values(branches_);
        return std::all_of(f.begin(), f.end(), [](double v) { return std::isfinite(v); });
    }

    static bool met_at(const HeldRefusal &ref, double g) {
        if (ref.on_surface)
            return (ref.side == 0 && g <= 0.0) || (ref.side == 1 && g >= 0.0);
        if (ref.side == 0)
            return ref.holds == HeldHolds::Gt ? (g <= 0.0) : (g < 0.0);
        return ref.holds == HeldHolds::Gt ? (g > 0.0) : (g >= 0.0);
    }

    // Whether a state with the residual `gs` is on or past the surface of the side `sl` holds,
    // and what it holds on the `other` side.
    bool past_or_on(const HeldRootSlot &sl, double gs, double &other) const {
        const double b = held(sl.slot);
        other = b != 0.0 ? 0.0 : 1.0;
        switch (sl.holds) {
        case HeldHolds::Gt:
        case HeldHolds::Ge:
            return (b != 0.0 && gs <= 0.0) || (b == 0.0 && gs >= 0.0);
        case HeldHolds::Eq:
            return (b != 0.0 && gs != 0.0) || (b == 0.0 && gs == 0.0);
        case HeldHolds::Ne:
            return (b != 0.0 && gs == 0.0) || (b == 0.0 && gs != 0.0);
        case HeldHolds::Sgn:
            other = b > 0.0 ? -1.0 : 1.0;
            return (b > 0.0 && gs <= 0.0) || (b < 0.0 && gs >= 0.0);
        }
        return false;
    }

    std::string declared(const HeldRefusal &ref, double g) const {
        std::ostringstream msg;
        msg << std::setprecision(17) << "The branch of '" << ref.owner << "' that branch slot "
            << ref.slot << " = " << held(ref.slot) << " holds";
        if (ref.on_surface) {
            msg << " is not finite on its surface, where '" << ref.op_text
                << "' is not a number, and the state at t = " << t_
                << " is on or past that surface (residual " << g << ").";
        } else {
            msg << " is read on its surface while the state is past it, and is not finite there "
                   "either: '"
                << ref.op_text << "' is not a number at t = " << t_ << " (residual " << g << ").";
        }
        return msg.str();
    }

    std::string past_surface(const HeldRootSlot &sl, double g) const {
        const std::string name = model_.species_names()[bad_];
        std::ostringstream msg;
        msg << std::setprecision(17) << "The right-hand side is not finite at t = " << t_
            << " on branch slot " << sl.slot << " = " << held(sl.slot) << ": d[" << name
            << "]/dt = " << f_[bad_] << " at " << name << " = " << x_[bad_] << " (residual " << g
            << "). The held engine refuses it rather than step past its surface.";
        return msg.str();
    }

    NetworkModel &model_;
    const HeldRootRuntime &rt_;
    const std::vector<double> &branches_;
    const double t_;
    const double *x_;
    std::vector<double> f_;
    std::size_t bad_ = 0; // the first species whose derivative is not finite
};

} // namespace

// Checks whether a non-finite RHS at (t, x) with branch vector `branches` is
// caused by a D8-refused branch (contract D8, PR #2302 accurate switch naming,
// and comment 5 MODEL0478740924 exp-pole overflow). Throws SolverFailure with
// flag "branch_not_finite" naming the offending branch slot if identified.
void maybe_refuse_d8_branch(NetworkModel &model, const HeldRootRuntime *rt,
                            const std::vector<double> &branches, double t, const double *x) {
    if (rt == nullptr || rt->plan == nullptr || branches.empty())
        return;
    BranchNotFinite refusal(model, *rt, branches, t, x);
    if (refusal.none())
        return;
    refusal.refuse_a_declared_branch();
    refusal.refuse_a_branch_past_its_surface();
}

// Contract D8: before flipping at a scheduled instant, check whether any
// departing branch has an `on_surface` D8 refusal (e.g. `log(X)` as counter
// clock `X` reaches 0). Reads it also with `clocks`, null for none, where the plan has them.
void check_departing_instant_d8(NetworkModel &model, const HeldRootRuntime *rt,
                                const std::vector<double> &branches, double t, const double *x,
                                const HeldInstant &instant, const HeldClocks *clocks) {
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
    if (clocks != nullptr) {
        std::vector<double> x_on(x, x + model.n_species());
        for (std::size_t j = 0; j < clocks->species.size(); ++j)
            x_on[static_cast<std::size_t>(clocks->species[j])] = clocks->at(j, t);
        maybe_refuse_d8_branch(model, rt, branches, t, x_on.data());
    }
}

// ── What the held host reads of a rooted surface (#2055) ───────────────────

double held_eval_root(NetworkModel &model, const HeldRootRuntime *roots, int r, double t,
                      const double *x) {
    roots->refresh(model, t, x);
    const HeldRootRuntime::RootEntry &re = roots->roots[static_cast<std::size_t>(r)];
    return model.evaluator().evaluate(re.residual_id) - re.lift;
}

void held_lift_surfaces(const HeldSolver &solver, HeldRootRuntime *roots, double t,
                        const double *x) {
    if (roots == nullptr)
        return;
    const std::vector<double> nothing(static_cast<std::size_t>(solver.data.model->n_species()));
    std::vector<int> species;
    std::vector<double> gx;
    double gt = 0.0;
    for (std::size_t r = 0; r < roots->roots.size(); ++r) {
        double &lift = roots->roots[r].lift;
        if (!roots->plan->roots[r].fades || lift != 0.0)
            continue;
        NetworkModel &model = *solver.data.model;
        const double g = held_eval_root(model, roots, static_cast<int>(r), t, x);
        held_eval_root_grad(model, roots, static_cast<int>(r), t, x, species, gx, gt);
        const double band = held::kHeldRestBand * std::sqrt(static_cast<double>(species.size())) *
                            held_state_tol_g(solver.tolerances(), nothing.data(), species, gx);
        // The residual may be the sum's negative: `0 - N`.
        const double sign = !gx.empty() && gx.front() < 0.0 ? -1.0 : 1.0;
        if (std::isfinite(band) && sign * g > 2.0 * band)
            lift = sign * band;
    }
}

void held_eval_roots(NetworkModel &model, const HeldRootRuntime *roots, double t, const double *x,
                     std::vector<double> &u) {
    const std::size_t nr = roots == nullptr ? 0 : roots->roots.size();
    u.resize(nr);
    if (nr == 0)
        return;
    roots->refresh(model, t, x);
    for (std::size_t r = 0; r < nr; ++r)
        u[r] = model.evaluator().evaluate(roots->roots[r].residual_id) - roots->roots[r].lift;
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
    if (!evaluated)
        roots->refresh(model, t, x);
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

bool held_read_at_row(NetworkModel &model, const HeldRootRuntime *roots,
                      std::vector<double> &branches, double t, const double *x) {
    if (roots == nullptr || roots->plan->at_rows.empty())
        return false;
    const NetworkModel::ReadPlan &reads = roots->at_row_reads;
    HeldRootRuntime::refresh(model, t, x, reads);
    // Whether a slot can change what a later one reads through a function or a rate.
    const bool passed_on = reads.full || !reads.functions.empty() || !reads.rates.empty();
    bool any = false;
    // Each comes after those it reads, so one pass gives them all.
    for (std::size_t k = 0; k < roots->plan->at_rows.size(); ++k) {
        const double val = model.evaluator().evaluate(roots->at_row_probe_ids[k]);
        double &cur = branches[static_cast<std::size_t>(roots->plan->at_rows[k].slot)];
        if (val == cur || (std::isnan(val) && std::isnan(cur)))
            continue;
        cur = val;
        any = true;
        model.set_branch_values(branches);
        if (passed_on)
            HeldRootRuntime::refresh(model, t, x, reads);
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
//     before it gets there (settles_on_a_moving_surface follows those). A
//     threshold that is itself a species is not seen to move: one that swings by
//     less than the tolerance can still mislead this.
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

namespace {

// A state at rest on the surface of a switch, within the tolerances of the run (issue #1451).
class RestOnSurface {
  public:
    RestOnSurface(const HeldSolver &solver, const HeldRootRuntime *roots,
                  std::vector<double> &branches, double t, double t_prev, double t_end,
                  const double *x)
        : data_(solver.data), model_(*solver.data.model), roots_(roots), branches_(branches),
          tol_(solver.tolerances()), t_(t), t_end_(t_end), horizon_(t_end - t_prev), x_(x),
          n_(static_cast<std::size_t>(model_.n_species())) {}

    // Takes up the surface `r`. False where it is none a state can rest on, or its state has not
    // `arrived` there: come within the band of it after it was further off.
    bool take(std::size_t r, char &arrived, bool from_root) {
        r_ = static_cast<int>(r);
        root_ = &roots_->plan->roots[r];
        if (roots_->slid_along(r_)) {
            arrived = 0; // the model has it there, and says which side it leaves on
            return false;
        }
        if (!root_->reads_state || !root_->has_jump || root_->surface_kind != HeldSurfaceKind::Zero)
            return false;
        if (roots_->roots[r].lift != 0.0)
            return false; // what jumps there is below the tolerances
        g_ = held_eval_root(model_, roots_, r_, t_, x_);
        if (!std::isfinite(g_))
            return false;
        if (arrived == 0 && g_ == 0.0)
            return false; // parked on surface since start, never left
        held_eval_root_grad(model_, roots_, r_, t_, x_, sp_, gx_, gt_);
        if (sp_.empty())
            return false;
        band_ = held::kHeldRestBand * std::sqrt(static_cast<double>(sp_.size())) *
                held_state_tol_g(tol_, x_, sp_, gx_);
        if (!(band_ > 0.0) || !std::isfinite(band_))
            return false;
        if (std::fabs(g_) > band_) {
            arrived = 1;
            return false;
        }
        if (arrived == 0 || !(horizon_ > 0.0))
            return false;
        return from_root || g_ != 0.0; // parked exactly on surface (G9), not rest
    }

    // Whether a flow says which side the state is on: its own, the far one, or its own a little
    // later. `crossed` is whether the run is crossing this very surface, and not another one.
    bool a_flow_settles_it(bool from_root, bool crossed) {
        f_own_ = flow(x_, false);
        const double speed = speed_of(f_own_, gt_);
        // A state its own side carries off the surface did not get there by that
        // side's flow: rounding put it there, however fast the flow is.
        const int side = held_branch_side(*root_, branches_);
        if (crossed && side != 0 && moves_by_itself())
            return settles_on_a_moving_surface(side, speed);
        const bool put_there = from_root && side * g_ <= 0.0 && side * speed > 0.0;
        if (!put_there && std::fabs(speed) * horizon_ > band_)
            return true;
        f_far_ = flow(x_, true);
        if (held_side_is_settled(side, speed, speed_of(f_far_, gt_), gt_, band_, horizon_))
            return true;
        return !put_there && moves_off_later();
    }

    // The run crossed surface `r` at a pole or a jump of its residual (RootHit::leaps). How far the
    // residual is from 0 says nothing there, so only this is asked: whether the flow it came on
    // carries the state over by more than the tolerances before the run ends, or it is rounding
    // that did, as where Y settles at `m` in `1/(Y - m) < 0`.
    bool rests_at_a_leap(std::size_t r) {
        r_ = static_cast<int>(r);
        root_ = &roots_->plan->roots[r];
        if (!root_->reads_state || !root_->has_jump || !(horizon_ > 0.0))
            return false;
        g_ = held_eval_root(model_, roots_, r_, t_, x_);
        f_own_ = flow(x_, false);
        if (carried_over())
            return false;
        f_far_ = flow(x_, true);
        return true;
    }

    // Refuses the run where a rate jumps across the leap by more than its tolerance.
    void refuse_a_jump_at_a_leap() {
        Jump largest;
        for (std::size_t i = 0; i < n_; ++i) {
            const double size = std::fabs(f_own_[i] - f_far_[i]);
            if (std::isfinite(size) && size * horizon_ > tol_.at(i, x_[i]) && size > largest.size)
                largest = {static_cast<int>(i), size};
        }
        if (largest.species < 0)
            return;
        std::ostringstream msg;
        msg << std::setprecision(17) << "At t=" << t_
            << " the state has come to rest on the surface of a state-dependent rate-law switch, "
               "at a pole or a jump of what it compares (residual '"
            << root_->residual_expr
            << "'): the flow carries it over by no more than the run's tolerances before t="
            << t_end_ << ", and across the surface the rate law jumps by " << largest.size
            << " in d" << model_.species_names()[static_cast<std::size_t>(largest.species)]
            << "/dt. Which branch the run reads from here is set by rounding, not by the "
               "model, so bngsim refuses rather than return either.";
        throw StateAtRest(msg.str());
    }

    // Refuses the run where a rate jumps across the surface by more than its tolerance.
    void refuse_a_jump() {
        const Jump jump = largest_jump();
        if (jump.species < 0)
            return;
        std::ostringstream msg;
        msg << std::setprecision(17) << "At t=" << t_
            << " the state has come to rest on the surface of a state-dependent "
            << "rate-law switch (residual '" << root_->residual_expr << "' = " << g_
            << ", within the " << band_
            << " the run's tolerances leave it): neither side's flow carries it onto the "
               "surface by more than that before t="
            << t_end_ << ", and across the surface the rate law jumps by " << jump.size << " in d"
            << model_.species_names()[static_cast<std::size_t>(jump.species)]
            << "/dt. Which branch the run reads from here is set by rounding, not by the "
               "model, so bngsim refuses rather than return either.";
        throw StateAtRest(msg.str());
    }

  private:
    struct Jump {
        int species = -1;
        double size = 0.0;
    };

    // Whether the flow the run came on carries the state across the leap it stands at. The gradient
    // beside a pole or a jump lies along the surface's normal, if not the way the residual goes. On
    // a pole itself it is not a number: it is read a small part of the tolerances off it then, and
    // where it is none there either, any species read that moves will do.
    bool carried_over() {
        const auto along = [&](const double *x) {
            held_eval_root_grad(model_, roots_, r_, t_, x, sp_, gx_, gt_);
            band_ = held::kHeldRestBand * std::sqrt(static_cast<double>(sp_.size())) *
                    held_state_tol_g(tol_, x_, sp_, gx_);
            return band_ > 0.0 && std::isfinite(band_) && std::isfinite(speed_of(f_own_, gt_));
        };
        const auto residual = [&](const std::vector<double> &f) { return speed_of(f, gt_); };
        if (along(x_))
            return goes_on(residual, band_);
        const std::vector<int> read = sp_;
        for (const double way : {1.0, -1.0}) {
            std::vector<double> x(x_, x_ + n_);
            for (std::size_t k = 0; k < read.size(); ++k) {
                const auto j = static_cast<std::size_t>(read[k]);
                x[j] += way * std::ldexp(tol_.at(j, x_[j]), -10) / static_cast<double>(k + 1);
            }
            if (along(x.data()))
                return goes_on(residual, band_);
        }
        return std::any_of(read.begin(), read.end(), [&](int i) {
            const auto j = static_cast<std::size_t>(i);
            return goes_on([j](const std::vector<double> &f) { return f[j]; },
                           held::kHeldRestBand * tol_.at(j, x_[j]));
        });
    }

    // Whether the flow the run came on takes what `speed` is the speed of further than `band`
    // before the run ends. A flow that dies away covers much less than its speed times the time
    // left: `Y' = m - Y` at 1e-12 from `m` goes 1e-12 further, however long the run. So the flow is
    // read again a band further on, where it has to go the same way still.
    template <class Speed> bool goes_on(const Speed &speed, double band) {
        const double now = speed(f_own_);
        if (!(std::fabs(now) * horizon_ > band))
            return false;
        const double dt = band / std::fabs(now);
        std::vector<double> x(x_, x_ + n_);
        for (std::size_t i = 0; i < n_; ++i)
            x[i] += dt * f_own_[i];
        std::vector<double> f(n_);
        derivs(std::min(t_ + dt, t_end_), x.data(), f.data());
        return speed(f) * now > 0.0; // NaN is not
    }

    // Whether the surface moves with the time, whatever the state does, or may: one that reads
    // `rateOf(S)` has no formula to say so.
    bool moves_by_itself() const {
        return !root_->grad_complete || roots_->roots[static_cast<std::size_t>(r_)].gt_id >= 0;
    }

    // Whether the model says which side the state is on after a crossing of a surface that moves by
    // itself. Its speed there does not: a threshold that swings by less than the tolerances goes
    // past the state fast, and comes back (issue #1451). So the state and the surface are followed.
    // Where the state comes out on the far side, the model takes it over. Where it does not, the
    // solver's error may have put it across, and what the far side does with it decides: pushed
    // back, it returns, and so it does if it comes out on its own side and is not carried further
    // across.
    bool settles_on_a_moving_surface(int side, double speed) {
        const int way = side * way_out(speed);
        if (way < 0)
            return true;
        f_far_ = flow(x_, true);
        const double push = side * (speed_of(f_far_, gt_) - speed) * horizon_;
        return push > band_ || (way > 0 && push >= -band_);
    }

    // The side of the surface on which the state first comes further from it than the band, on the
    // branches held: the sign of the residual there, or 0 where it does not come out over the
    // horizon. The state goes on at its present speed, for as long as its flow there still points
    // the same way. After that the flow has died away, and the state is taken to stay where it is.
    int way_out(double speed) {
        const double own = speed_of(f_own_, 0.0);
        std::vector<double> x(n_), f(n_);
        const auto side_after = [&](double s) {
            for (std::size_t i = 0; i < n_; ++i)
                x[i] = x_[i] + s * f_own_[i];
            if (std::fabs(own) * s > 0.25 * band_) {
                derivs(t_ + s, x.data(), f.data());
                if (!(speed_of(f, 0.0) * own > 0.0))
                    std::copy(x_, x_ + n_, x.begin());
            }
            const double g = held_eval_root(model_, roots_, r_, t_ + s, x.data());
            return g > band_ ? 1 : g < -band_ ? -1 : 0;
        };
        const double first = std::min(band_ / std::fabs(speed), horizon_ / 16.0) / 4.0;
        for (double s = std::max(first, std::numeric_limits<double>::epsilon() * horizon_);
             s < horizon_; s *= 1.5)
            if (const int way = side_after(s); way != 0)
                return way;
        return side_after(horizon_);
    }

    void derivs(double t, const double *x, double *f) {
        if (roots_->sliding())
            roots_->slides->flows(t, x, f);
        else
            derivs_as_stepped(data_, t, x, f);
    }

    // The derivatives at `x` on the branches held, or with this surface's on the other side if
    // `across`.
    std::vector<double> flow(const double *x, bool across) {
        std::vector<double> f(n_);
        if (!across) {
            derivs(t_, x, f.data());
            return f;
        }
        std::vector<double> saved = branches_;
        for (const HeldRootSlot &sl : root_->slots) {
            double &bv = branches_[static_cast<std::size_t>(sl.slot)];
            bv = (sl.holds == HeldHolds::Sgn) ? (bv > 0.0 ? -1.0 : 1.0) : (bv != 0.0 ? 0.0 : 1.0);
        }
        model_.set_branch_values(branches_);
        bool rhs_changed = false;
        held_update_dependents(model_, roots_, branches_, t_, x, rhs_changed);
        derivs(t_, x, f.data());
        branches_ = std::move(saved);
        model_.set_branch_values(branches_);
        return f;
    }

    // The residual's speed on the flow `f`.
    double speed_of(const std::vector<double> &f, double gt) const {
        double speed = gt;
        for (std::size_t k = 0; k < sp_.size(); ++k)
            speed += gx_[k] * f[static_cast<std::size_t>(sp_[k])];
        return speed;
    }

    // Whether its own side's flow, a tenth of the horizon on, carries the state off the surface.
    bool moves_off_later() {
        const double t_later = std::min(t_end_, t_ + 0.1 * horizon_);
        if (!(t_later > t_))
            return false;
        std::vector<double> f(n_);
        derivs(t_later, x_, f.data());
        std::vector<int> sp;
        std::vector<double> gx;
        double speed = 0.0;
        held_eval_root_grad(model_, roots_, r_, t_later, x_, sp, gx, speed);
        for (std::size_t k = 0; k < sp.size(); ++k)
            speed += gx[k] * f[static_cast<std::size_t>(sp[k])];
        return std::fabs(speed) * horizon_ > band_;
    }

    // The largest jump of a rate across the surface, of those over the run's tolerance. Each is
    // read with the state moved onto the surface, and where it is not finite there, where the
    // state stands, if it is about as large as far again from the surface: a rate with a pole on
    // the surface differs by the distance, not by a jump.
    Jump largest_jump() {
        double norm2 = 0.0;
        for (const double v : gx_)
            norm2 += v * v;
        const double step = norm2 > 0.0 && g_ != 0.0 ? g_ / norm2 : 0.0;
        std::vector<double> own_on;
        std::vector<double> far_on;
        std::vector<double> own_off;
        std::vector<double> far_off;
        if (step != 0.0) {
            const int side = held_branch_side(*root_, branches_);
            const bool gone = all_but_gone(side) && all_but_gone(-side);
            own_on = flow((gone ? shrunk(side) : moved_onto(norm2)).data(), false);
            far_on = flow((gone ? shrunk(-side) : moved_onto(norm2)).data(), true);
            if (!held::all_finite(own_on) || !held::all_finite(far_on)) {
                const std::vector<double> x_off = moved_by(step);
                own_off = flow(x_off.data(), false);
                far_off = flow(x_off.data(), true);
            }
        }
        Jump largest;
        for (std::size_t i = 0; i < n_; ++i) {
            const bool on = step != 0.0 && std::isfinite(own_on[i]) && std::isfinite(far_on[i]);
            const double own = on ? own_on[i] : f_own_[i];
            const double other = on ? far_on[i] : f_far_[i];
            if (!std::isfinite(own) || !std::isfinite(other))
                continue;
            const double size = std::fabs(own - other);
            if (!on && !own_off.empty() && std::isfinite(own_off[i]) && std::isfinite(far_off[i]) &&
                !(std::fabs(std::fabs(own_off[i] - far_off[i]) - size) <= 0.5 * size))
                continue;
            const double unit = tol_.at(i, x_[i]);
            if (size * horizon_ > unit && size > largest.size)
                largest = {static_cast<int>(i), size};
        }
        return largest;
    }

    // The state moved onto the surface. One step along a gradient read by differences leaves a
    // thousandth of the way, and there a bend `v*(p - 1/2)` of a large `v` looks like a jump.
    std::vector<double> moved_onto(double norm2) const {
        double way = -g_ / norm2;
        std::vector<double> x = moved_by(way);
        for (int again = 0; again < 3; ++again) {
            const double g = held_eval_root(model_, roots_, r_, t_, x.data());
            if (!(std::fabs(g) < std::fabs(g_)) || g == 0.0) // NaN is not
                break;
            way -= g / norm2;
            x = moved_by(way);
        }
        return x;
    }

    // Whether all that the residual reads is 0 as far as the tolerances tell, and the surface
    // goes through 0: `S + I > 0` once both have died out. What is left of S and I is then the
    // solver's error, of either sign, and `S*I/(S + I)` there is as large as rounding makes it.
    // One species alone is moved onto the surface, to 0 itself.
    bool all_but_gone(int side) const {
        if (sp_.size() < 2)
            return false;
        double parts = 0.0;
        for (std::size_t k = 0; k < sp_.size(); ++k)
            parts += std::fabs(gx_[k] * x_[static_cast<std::size_t>(sp_[k])]);
        return parts <= band_ &&
               side * held_eval_root(model_, roots_, r_, t_, shrunk(side).data()) > 0.0;
    }

    // The state with what the residual reads next to 0, and with the signs that put it on
    // `side`. A millionth of what is left is not near enough: its square root is a thousandth.
    std::vector<double> shrunk(int side) const {
        std::vector<double> x(x_, x_ + n_);
        for (std::size_t k = 0; k < sp_.size(); ++k) {
            double &at = x[static_cast<std::size_t>(sp_[k])];
            at = std::copysign(1e-60 * at, side * gx_[k]);
        }
        return x;
    }

    std::vector<double> moved_by(double step) const {
        std::vector<double> x(x_, x_ + n_);
        for (std::size_t k = 0; k < sp_.size(); ++k)
            x[static_cast<std::size_t>(sp_[k])] += step * gx_[k];
        return x;
    }

    CvodeUserData &data_;
    NetworkModel &model_;
    const HeldRootRuntime *roots_;
    std::vector<double> &branches_;
    const held::Tolerances tol_;
    const double t_;
    const double t_end_;
    const double horizon_;
    const double *x_;
    const std::size_t n_;
    // The surface taken up: its residual and gradient at the state, and the residual's band.
    int r_ = 0;
    const HeldRoot *root_ = nullptr;
    double g_ = 0.0;
    double gt_ = 0.0;
    double band_ = 0.0;
    std::vector<int> sp_;
    std::vector<double> gx_;
    std::vector<double> f_own_;
    std::vector<double> f_far_;
};

} // namespace

void held_check_rest(const HeldSolver &solver, const HeldRootRuntime *roots,
                     std::vector<double> &branches, std::vector<char> &rest_arrived, double t,
                     double t_prev, double t_end, const double *x, bool from_root,
                     const std::vector<RootHit> &hits) {
    if (roots == nullptr || roots->plan->roots.empty())
        return;
    const std::size_t nr = roots->plan->roots.size();
    if (rest_arrived.size() != nr)
        rest_arrived.assign(nr, 0);
    // Where no rate reads a slot of a surface, nor a slot that turns with another, the flows on its
    // two sides are one, and no rate jumps there. Every row asks this, so such a surface is not
    // read.
    const auto in_rhs = [](const auto &one) { return one.in_rhs; };
    const auto &turn_with_another = roots->plan->dependents;
    const bool any_turns_a_rate =
        std::any_of(turn_with_another.begin(), turn_with_another.end(), in_rhs);
    RestOnSurface rest(solver, roots, branches, t, t_prev, t_end, x);
    for (std::size_t r = 0; r < nr; ++r) {
        const std::vector<HeldRootSlot> &slots = roots->plan->roots[r].slots;
        if (!any_turns_a_rate && std::none_of(slots.begin(), slots.end(), in_rhs))
            continue;
        const auto hit = std::find_if(hits.begin(), hits.end(), [r](const RootHit &h) {
            return h.surface == static_cast<int>(r);
        });
        const bool crossed = hit != hits.end();
        if (crossed && hit->leaps) {
            if (rest.rests_at_a_leap(r))
                rest.refuse_a_jump_at_a_leap();
        } else if (rest.take(r, rest_arrived[r], from_root) &&
                   !rest.a_flow_settles_it(from_root, crossed)) {
            rest.refuse_a_jump();
        }
    }
}

static std::string time_text(double t) {
    std::ostringstream out;
    out << std::setprecision(17) << t;
    return out.str();
}

std::string held_slots_text(const std::vector<int> &slots) {
    std::ostringstream out;
    for (std::size_t k = 0; k < slots.size(); ++k)
        out << (k > 0 ? ", " : "") << "branch slot " << slots[k];
    return out.str();
}

[[noreturn]] void held_throw_slide(double t, const std::vector<int> &slots) {
    throw SolverFailure("At t = " + time_text(t) + " the flows on both sides of the surface of " +
                            held_slots_text(slots) +
                            " point into it, and the held engine cannot follow the slide along "
                            "it: a rate there has no value on the surface itself, or the surface "
                            "has no gradient, or moves with the switch.",
                        "held_slide");
}

[[noreturn]] void held_throw_slide_not_unique(double t, const std::vector<int> &slots,
                                              const std::string &what) {
    throw SolverFailure("At t = " + time_text(t) + " the state slides along the surfaces of " +
                            held_slots_text(slots) + " at once, and " + what +
                            " reads whether they hold together. The slide fixes how much of the "
                            "time each holds, but not how much of it both do, so that has no "
                            "single value there, and bngsim refuses rather than pick one.",
                        "slide_not_unique");
}

[[noreturn]] void held_refuse_columns_on_a_slide(double t, const std::vector<int> &slots) {
    throw SensitivityUnsupported(
        "Forward sensitivity: at t = " + time_text(t) +
        " the state is held on the surface of a state-dependent rate-law switch (" +
        held_slots_text(slots) +
        "), with the flow on each side pointing into it. It slides along the surface, on neither "
        "branch of the rate law, and the sensitivity there is that of neither. Drop sensitivities "
        "for this run, or write the held value as an algebraic constraint.");
}

[[noreturn]] void held_throw_branch_not_unique(double t, const std::vector<int> &slots) {
    throw SolverFailure("At t = " + time_text(t) +
                            " the joint classification of switches located together (" +
                            held_slots_text(slots) +
                            ") has more than one valid leaving branch, and the condition as "
                            "written holds on none of them (contract D16).",
                        "branch_not_unique");
}

double held_state_tol_g(const held::Tolerances &tol, const double *x,
                        const std::vector<int> &species, const std::vector<double> &gx) {
    double sum_sq = 0.0;
    for (std::size_t k = 0; k < species.size(); ++k) {
        const int j = species[k];
        const double c = std::fabs(gx[k]) * tol.at(static_cast<std::size_t>(j), x[j]);
        sum_sq += c * c;
    }
    return std::sqrt(sum_sq);
}

double held_rounding_g(const double *x, const std::vector<int> &species,
                       const std::vector<double> &gx, double others) {
    double terms = std::fabs(others);
    for (std::size_t k = 0; k < species.size(); ++k)
        terms += std::fabs(gx[k] * x[species[k]]);
    return held::kHeldOnToRounding * terms;
}

double held_root_tol_g(const HeldRoot &root, const held::Tolerances &tol, const double *x,
                       const std::vector<int> &species, const std::vector<double> &gx) {
    if (!root.reads_state || species.empty())
        return 0.0;
    return held_state_tol_g(tol, x, species, gx);
}

// The time a held run with roots to find sizes CVODE's first step after a
// restart for: `horizon`, its next scheduled stop or its end, and never a row
// before it, so the rows asked for do not move its steps (contract G6). Past
// refuse_a_restart_too_far's gate that step would lose the run: it is sized for
// `target`, the next row, as the previous engine sizes its own, and refused where
// that is past the gate too. The times are on the solver's clock `clock`.
double held_first_step_target(void *cvode_mem, NetworkModel &model, N_Vector y, double target,
                              double horizon, double rtol, double atol,
                              const std::vector<double> &atol_v, const SolverClock &clock) {
    if (!(scale_a_restart_overreaches(cvode_mem, model, y, horizon, rtol, atol, atol_v, clock) >
          0.0))
        return horizon;
    refuse_a_restart_too_far(cvode_mem, model, y, target, rtol, atol, atol_v, clock);
    return target;
}

namespace {

// Compiles the expressions of a plan's surfaces, dependents, refusals and flow scales, and
// checks every index the plan names before a run reads it.
class RootCompiler {
  public:
    RootCompiler(const HeldPlan &plan, const NetworkModel &model,
                 std::function<int(const std::string &)> compile)
        : plan_(plan), model_(model), compile_(std::move(compile)) {}

    HeldRootRuntime compiled() {
        rt_.plan = &plan_;
        rt_.roots.reserve(plan_.roots.size());
        for (std::size_t r = 0; r < plan_.roots.size(); ++r)
            add_surface(static_cast<int>(r), plan_.roots[r]);
        rt_.event_roots.reserve(plan_.event_roots.size());
        for (std::size_t k = 0; k < plan_.event_roots.size(); ++k)
            add_event_root(static_cast<int>(k), plan_.event_roots[k]);
        add_what_is_read_at_a_flip();
        find_reads();
        return std::move(rt_);
    }

  private:
    void add_surface(int r, const HeldRoot &root) {
        if (root.slots.empty())
            throw std::invalid_argument("run_held: HeldRoot " + std::to_string(r) +
                                        " has no slots");
        HeldRootRuntime::RootEntry re;
        re.residual_id = compile_(root.residual_expr);
        re.gt_id = time_partial(root.gt_expr);
        re.gx_ids = state_partials(root.gx, "HeldRoot.gx");
        re.gp_ids = column_partials(root.gp, "HeldRoot.gp");
        re.roundn_scale_ids.reserve(root.slots.size());
        for (const HeldRootSlot &sl : root.slots) {
            check_slot(sl.slot, "HeldRootSlot");
            for (int sp : sl.affects)
                check_species(sp, "HeldRootSlot.affects");
            re.roundn_scale_ids.push_back(
                sl.roundn_scale_expr.empty() ? -1 : compile_(sl.roundn_scale_expr));
        }
        re.cvode_offset = rt_.n_cvode_roots;
        re.n_cvode_slots = (root.surface_kind == HeldSurfaceKind::Zero) ? 1 : 2;
        if (re.n_cvode_slots == 1) {
            add_root_function(r, 0, -1, -1);
        } else {
            add_root_function(r, -1, -1, -1);
            add_root_function(r, +1, -1, -1);
        }
        rt_.roots.push_back(std::move(re));
    }

    void add_event_root(int k, const HeldEventRoot &root) {
        if (root.event_idx < 0 || root.event_idx >= model_.n_events())
            throw std::invalid_argument("run_held: HeldEventRoot event_idx " +
                                        std::to_string(root.event_idx) + " is out of range [0, " +
                                        std::to_string(model_.n_events()) + ")");
        HeldRootRuntime::EventRootEntry er;
        er.event_idx = root.event_idx;
        er.has_residual = !root.residual_expr.empty();
        er.is_equality = root.is_equality;
        if (er.has_residual)
            er.residual_id = compile_(root.residual_expr);
        er.gt_id = time_partial(root.gt_expr);
        er.gx_ids = state_partials(root.gx, "HeldEventRoot.gx");
        er.gp_ids = column_partials(root.gp, "HeldEventRoot.gp");
        er.cvode_slot = rt_.n_cvode_roots;
        add_root_function(-1, 0, root.event_idx, k);
        rt_.event_roots.push_back(std::move(er));
    }

    void find_reads() {
        std::vector<int> ids;
        for (const HeldRootRuntime::RootEntry &re : rt_.roots) {
            ids.push_back(re.residual_id);
            ids.insert(ids.end(), re.gx_ids.begin(), re.gx_ids.end());
            if (re.gt_id >= 0)
                ids.push_back(re.gt_id);
        }
        for (const HeldRootRuntime::EventRootEntry &er : rt_.event_roots)
            ids.push_back(
                er.has_residual
                    ? er.residual_id
                    : model_.events()[static_cast<std::size_t>(er.event_idx)].trigger_expr_idx);
        rt_.reads = model_.kept_read_plan(ids, /*with_rates=*/true);
        if (rt_.reads.full)
            return;
        std::vector<int> &species = rt_.read_species;
        if (!rt_.reads.rates.empty()) { // a rate may read any of them
            species.resize(static_cast<std::size_t>(model_.n_species()));
            std::iota(species.begin(), species.end(), 0);
            return;
        }
        species = rt_.reads.species;
        for (const int oi : rt_.reads.observables)
            for (const auto &entry : model_.observables()[static_cast<std::size_t>(oi)].entries)
                if (entry.species_index >= 1 && entry.species_index <= model_.n_species())
                    species.push_back(entry.species_index - 1);
        std::sort(species.begin(), species.end());
        species.erase(std::unique(species.begin(), species.end()), species.end());
    }

    void add_what_is_read_at_a_flip() {
        rt_.dep_probe_ids.reserve(plan_.dependents.size());
        for (const HeldDependent &dep : plan_.dependents) {
            check_slot(dep.slot, "HeldDependent");
            rt_.dep_probe_ids.push_back(compile_(dep.probe_expr));
        }
        rt_.at_row_probe_ids.reserve(plan_.at_rows.size());
        for (const HeldDependent &slot : plan_.at_rows) {
            check_slot(slot.slot, "HeldPlan.at_rows");
            rt_.at_row_probe_ids.push_back(compile_(slot.probe_expr));
        }
        if (!plan_.at_rows.empty())
            rt_.at_row_reads = model_.kept_read_plan(rt_.at_row_probe_ids, /*with_rates=*/true);
        rt_.refusal_residual_ids.reserve(plan_.refusals.size());
        for (const HeldRefusal &ref : plan_.refusals) {
            check_slot(ref.slot, "HeldRefusal");
            rt_.refusal_residual_ids.push_back(compile_(ref.residual_expr));
        }
        rt_.flow_scales.reserve(plan_.flow_scales.size());
        for (const HeldPartial &fs : plan_.flow_scales) {
            check_species(fs.species, "HeldPlan.flow_scales");
            rt_.flow_scales.push_back({fs.species, compile_(fs.expr)});
        }
    }

    // One function CVODE watches: a surface's (or one end of its cell), or an event's.
    void add_root_function(int surface, int boundary, int event_idx, int event_root) {
        ++rt_.n_cvode_roots;
        rt_.slot_to_surface.push_back(surface);
        rt_.slot_to_boundary.push_back(boundary);
        rt_.slot_to_event_idx.push_back(event_idx);
        rt_.slot_to_event_root.push_back(event_root);
        const bool reads_state =
            event_root >= 0 ? plan_.event_roots[static_cast<std::size_t>(event_root)].reads_state
                            : plan_.roots[static_cast<std::size_t>(surface)].reads_state;
        rt_.slot_reads_time_alone.push_back(reads_state ? 0 : 1);
    }

    int time_partial(const std::string &expr) {
        return (!expr.empty() && expr != "0") ? compile_(expr) : -1;
    }

    std::vector<int> state_partials(const std::vector<HeldPartial> &partials, const char *where) {
        std::vector<int> ids;
        ids.reserve(partials.size());
        for (const HeldPartial &p : partials) {
            check_species(p.species, where);
            ids.push_back(compile_(p.expr));
        }
        return ids;
    }

    std::vector<int> column_partials(const std::vector<HeldParamPartial> &partials,
                                     const char *where) {
        std::vector<int> ids;
        ids.reserve(partials.size());
        for (const HeldParamPartial &p : partials) {
            if (p.column < 0)
                throw std::invalid_argument(std::string("run_held: ") + where + " column " +
                                            std::to_string(p.column) + " is negative");
            ids.push_back(compile_(p.expr));
        }
        return ids;
    }

    void check_slot(int slot, const char *where) const {
        check_index(slot, static_cast<int>(plan_.branches.size()), "slot", where);
    }

    void check_species(int species, const char *where) const {
        check_index(species, model_.n_species(), "species", where);
    }

    static void check_index(int i, int n, const char *what, const char *where) {
        if (i < 0 || i >= n)
            throw std::invalid_argument(std::string("run_held: ") + where + " " + what + " " +
                                        std::to_string(i) + " is out of range [0, " +
                                        std::to_string(n) + ")");
    }

    const HeldPlan &plan_;
    const NetworkModel &model_;
    std::function<int(const std::string &)> compile_;
    HeldRootRuntime rt_;
};

} // namespace

// The plan's surfaces with their expressions compiled in Impl's cached expression table.
HeldRootRuntime CvodeSimulator::Impl::compile_held_roots(const HeldPlan &plan) {
    return RootCompiler(plan, model,
                        [this](const std::string &text) { return compile_held_expr(text); })
        .compiled();
}

} // namespace bngsim
