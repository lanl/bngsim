// What held::run asks of a run that carries forward-sensitivity columns.

#include "held_columns_host.hpp"

#include "crossing_record.hpp"
#include "held_turn_search.hpp"
#include "value_difference.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace bngsim {

namespace {

// The step of a central difference in a value of size `value`.
double difference_step(double value, double fraction) {
    const double h = fraction * std::fabs(value);
    return h == 0.0 ? 1e-9 : h;
}

double finite_or_zero(double d) { return std::isfinite(d) ? d : 0.0; }

} // namespace

// Updates Species::volume_factor from the current parameter values without touching
// initial_conc / concentration.
void CvodeSimulator::Impl::HeldColumnsHost::refresh_volume_factors() {
    const auto &params = impl_.model.parameters();
    auto &species = const_cast<std::vector<Species> &>(impl_.model.species());
    for (auto &sp : species) {
        if (sp.volume_param_idx0 >= 0 &&
            static_cast<std::size_t>(sp.volume_param_idx0) < params.size()) {
            sp.volume_factor = params[static_cast<std::size_t>(sp.volume_param_idx0)].value;
        }
    }
}

// The slots are set again last: one may have been flipped since parameters_changed() last
// copied them into the values the run holds as nominal.
void CvodeSimulator::Impl::HeldColumnsHost::restore_nominal() {
    impl_.restore_nominal_params(sens_);
    refresh_volume_factors();
    if (!branches_.empty())
        impl_.model.set_branch_values(branches_);
}

std::string CvodeSimulator::Impl::HeldColumnsHost::listed(const std::vector<int> &which) const {
    std::string out;
    for (std::size_t k = 0; k < which.size(); ++k) {
        if (k > 0)
            out += k + 1 == which.size() ? " and " : ", ";
        out += names_[static_cast<std::size_t>(which[k])];
    }
    return out;
}

// Contract D12 (a): the narrowest class, so that the other columns may run without these
// (compute_all_sensitivities retries one at a time).
void CvodeSimulator::Impl::HeldColumnsHost::refuse_columns(double t,
                                                           const std::vector<int> &at_a_tie,
                                                           const std::vector<int> &no_tau,
                                                           const held::Crossers &there) {
    std::ostringstream msg;
    msg << std::setprecision(17) << "Forward sensitivity is refused at t = " << t
        << " for the column" << (at_a_tie.size() + no_tau.size() > 1 ? "s" : "") << " of ";
    if (!at_a_tie.empty()) {
        msg << listed(at_a_tie)
            << ": switches cross together there, and which crosses first changes the "
               "result, so the solution has no derivative with respect to "
            << (at_a_tie.size() > 1 ? "them" : "it") << " there";
        if (!no_tau.empty())
            msg << "; and of ";
    }
    if (!no_tau.empty()) {
        msg << listed(no_tau) << ": the time a switch crosses there has no derivative "
            << "with respect to " << (no_tau.size() > 1 ? "them" : "it");
    }
    const char *join = ". Crossing there: ";
    for (const int ei : there.events) {
        const std::string &id = impl_.model.events()[static_cast<std::size_t>(ei)].id;
        msg << std::exchange(join, "; ") << "event '" << (id.empty() ? std::to_string(ei) : id)
            << "'";
    }
    for (const int slot : there.slots)
        msg << std::exchange(join, "; ") << "branch slot " << slot;
    msg << ". The other columns may be run without "
        << (at_a_tie.size() + no_tau.size() > 1 ? "these" : "this one") << ".";
    throw SensitivityRefusedForParameters(msg.str());
}

void CvodeSimulator::Impl::HeldColumnsHost::refuse_columns_off_corners(double t, double ran,
                                                                       const double *x,
                                                                       const double *s) {
    if (!corners_.any())
        return;
    restore_nominal();
    const auto n = static_cast<std::size_t>(n_);
    std::vector<HypotCorners::Column> columns;
    for (int c = 0; c < sens_.n_total; ++c) {
        const auto j = static_cast<std::size_t>(c);
        const double *column = s + j * n;
        // What adds up to a tolerance of the column at the most is in the solver's error: a column
        // that ran out with u, as that of its rate of decay does.
        const sunrealtype *atol_s = N_VGetArrayPointer(sens_.abstolS.arr[c]);
        std::vector<double> error(n);
        for (std::size_t i = 0; i < n; ++i)
            error[i] = (solver_.tol.rtol * std::fabs(column[i]) + atol_s[i]) / ran;
        columns.push_back({column, c < sens_.n_p ? sens_.param_indices[j] : -1, std::move(error)});
    }
    const HypotCorners::Found found = corners_.of_a_run(t, x, columns, solver_.tol.rtol);
    impl_.sync_model_at(t, x, n_);
    if (found.columns.empty())
        return;
    const bool several = found.columns.size() > 1;
    std::ostringstream msg;
    msg << std::setprecision(17) << "Forward sensitivity is refused at t = " << t
        << " for the column" << (several ? "s" : "") << " of " << listed(found.columns)
        << ": the state rests on the corner of " << corners_.name(found) << ", and a change of "
        << listed(found.columns)
        << " moves u or v. The slope of hypot there for an increase is the opposite of the one "
           "for a decrease, so the solution has no derivative with respect to "
        << (several ? "them" : "it") << ". The other columns may be run without "
        << (several ? "these" : "this one") << ".";
    throw SensitivityRefusedForParameters(msg.str());
}

// ─── Rooted surfaces ────────────────────────────────────────────────────────

void CvodeSimulator::Impl::HeldColumnsHost::difference_in_parameters(
    double t, const double *x, const std::function<double()> &value, std::vector<double> &gp) {
    for (int c = 0; c < sens_.n_p; ++c) {
        const int idx = sens_.param_indices[static_cast<std::size_t>(c)];
        const double p0 = parameter(idx);
        const double h = difference_step(p0, 1e-6);
        const auto value_at = [&](double p) {
            parameter(idx) = p;
            follow_parameter(idx);
            impl_.sync_model_at(t, x, n_);
            return value();
        };
        const double hi = value_at(p0 + h);
        const double lo = value_at(p0 - h);
        restore_nominal();
        gp[static_cast<std::size_t>(c)] = finite_or_zero((hi - lo) / (2.0 * h));
    }
    impl_.sync_model_at(t, x, n_);
}

void CvodeSimulator::Impl::HeldColumnsHost::eval_root_gp(int r, double t, const double *x,
                                                         std::vector<double> &gp) {
    gp.assign(static_cast<std::size_t>(sens_.n_total), 0.0);
    if (!has_surface(r))
        return;
    restore_nominal();
    NetworkModel &model = impl_.model;
    const HeldRoot &root = roots_->plan->roots[static_cast<std::size_t>(r)];
    if (!root.gp_complete) {
        // A residual whose ∂g/∂p could not be differentiated symbolically (SBML `rateOf(S)`,
        // `tgamma`, or the volume of a compartment of several species given as amounts).
        difference_in_parameters(
            t, x, [&] { return held_eval_root(model, roots_, r, t, x); }, gp);
        return;
    }
    if (root.gp.empty())
        return;
    model.set_current_time(t);
    model.update_observables(x);
    model.evaluate_functions(t, /*with_deferred=*/false);
    if (model.uses_rateof()) {
        model.refresh_rateof_derivs(t, x);
        model.evaluate_functions(t, /*with_deferred=*/false);
    }
    const auto &ids = roots_->roots[static_cast<std::size_t>(r)].gp_ids;
    for (std::size_t k = 0; k < root.gp.size(); ++k) {
        const int col = root.gp[k].column;
        if (col >= 0 && col < sens_.n_p)
            gp[static_cast<std::size_t>(col)] = model.evaluator().evaluate(ids[k]);
    }
}

double CvodeSimulator::Impl::HeldColumnsHost::root_tol_g(int r, const double *x,
                                                         const std::vector<int> &species,
                                                         const std::vector<double> &gx) const {
    if (!has_surface(r))
        return 0.0;
    return held_root_tol_g(roots_->plan->roots[static_cast<std::size_t>(r)], solver_.tol, x,
                           species, gx);
}

// By a difference along each column: the state moves with it, and its parameter.
void CvodeSimulator::Impl::HeldColumnsHost::eval_gdot_column_moves(int r, double t, const double *x,
                                                                   const double *s,
                                                                   std::vector<int> &moving_cols) {
    moving_cols.clear();
    if (!has_surface(r))
        return;
    restore_nominal();
    std::vector<double> f(static_cast<std::size_t>(n_), 0.0);
    std::vector<int> sp;
    std::vector<double> gx;
    double gt = 0.0;
    const auto gdot_at = [&](const std::vector<double> &at) {
        derivs_as_stepped(*solver_.data, t, at.data(), f.data());
        held_eval_root_grad(impl_.model, roots_, r, t, at.data(), sp, gx, gt);
        double gdot = gt;
        for (std::size_t k = 0; k < sp.size(); ++k)
            gdot += gx[k] * f[static_cast<std::size_t>(sp[k])];
        return gdot;
    };
    std::vector<double> moved(static_cast<std::size_t>(n_));
    for (int c = 0; c < sens_.n_total; ++c) {
        const double *sc = s + static_cast<std::size_t>(c) * n_;
        const int idx = c < sens_.n_p ? sens_.param_indices[static_cast<std::size_t>(c)] : -1;
        const double p0 = idx >= 0 ? parameter(idx) : 0.0;
        double size = 1.0;
        if (idx >= 0) {
            size = std::max(size, std::fabs(p0));
        } else {
            for (int i = 0; i < n_; ++i)
                if (sc[i] != 0.0)
                    size = std::max(size, std::fabs(x[i]));
        }
        const double h = 1e-6 * size;
        const auto probe = [&](double dir) {
            for (int i = 0; i < n_; ++i)
                moved[static_cast<std::size_t>(i)] = x[i] + dir * h * sc[i];
            if (idx >= 0) {
                parameter(idx) = p0 + dir * h;
                follow_parameter(idx);
                impl_.sync_model_at(t, moved.data(), n_);
            }
            return gdot_at(moved);
        };
        const double hi = probe(+1.0);
        const double lo = probe(-1.0);
        restore_nominal();
        impl_.sync_model_at(t, x, n_);
        const double rounding = std::max(1.0, std::fabs(hi) + std::fabs(lo)) *
                                std::sqrt(std::numeric_limits<double>::epsilon());
        if (!std::isfinite(hi) || !std::isfinite(lo) || std::fabs((hi - lo) / (2.0 * h)) > rounding)
            moving_cols.push_back(c);
    }
}

void CvodeSimulator::Impl::HeldColumnsHost::check_root_comoving(double t,
                                                                const std::vector<double> &tau) {
    impl_.comoving_refuse_without_a_case(sens_, t, tau);
    // Issue #958: with the frames off for the model's events, a column that would have
    // entered one here is refused, as run()'s comoving_enter refuses it at a state crossing.
    if (sens_.comoving.off_for_events)
        impl_.comoving_refuse_without_a_frame(sens_, t, tau, kComovingStateSwitchRelTol);
}

// ─── The time a rooted trigger crosses at ───────────────────────────────────

CvodeSimulator::Impl::HeldColumnsHost::TriggerPartials
CvodeSimulator::Impl::HeldColumnsHost::trigger_partials(std::size_t event_root, double t,
                                                        const double *x) {
    const auto &planned = plan_.event_roots[event_root];
    const auto &compiled = roots_->event_roots[event_root];
    auto &eval = impl_.model.evaluator();
    TriggerPartials out;
    if (planned.grad_complete) {
        for (std::size_t k = 0; k < planned.gx.size(); ++k) {
            out.species.push_back(planned.gx[k].species);
            out.gx.push_back(eval.evaluate(compiled.gx_ids[k]));
        }
        out.gt = compiled.gt_id >= 0 ? eval.evaluate(compiled.gt_id) : 0.0;
    } else {
        const auto residual_at = [&](double at, const double *state) {
            impl_.sync_model_at(at, state, n_);
            return eval.evaluate(compiled.residual_id);
        };
        std::vector<double> moved(x, x + n_);
        for (int j = 0; j < n_; ++j) {
            const auto uj = static_cast<std::size_t>(j);
            const double h = difference_step(x[j], 1e-6);
            moved[uj] = x[j] + h;
            const double hi = residual_at(t, moved.data());
            moved[uj] = x[j] - h;
            const double lo = residual_at(t, moved.data());
            moved[uj] = x[j];
            const double d = (hi - lo) / (2.0 * h);
            if (std::isfinite(d) && d != 0.0) {
                out.species.push_back(j);
                out.gx.push_back(d);
            }
        }
        const double ht = std::max(1e-6 * std::fabs(t), 1e-12);
        const double hi = residual_at(t + ht, x);
        const double lo = residual_at(t - ht, x);
        out.gt = finite_or_zero((hi - lo) / (2.0 * ht));
        impl_.sync_model_at(t, x, n_);
    }
    out.gp.assign(static_cast<std::size_t>(sens_.n_total), 0.0);
    if (planned.gp_complete) {
        for (std::size_t k = 0; k < planned.gp.size(); ++k) {
            const int col = planned.gp[k].column;
            if (col >= 0 && col < sens_.n_p)
                out.gp[static_cast<std::size_t>(col)] = eval.evaluate(compiled.gp_ids[k]);
        }
    } else {
        difference_in_parameters(
            t, x, [&] { return eval.evaluate(compiled.residual_id); }, out.gp);
    }
    return out;
}

held::HeldEventRootTau CvodeSimulator::Impl::HeldColumnsHost::eval_event_root_tau(
    int event_idx, double t, double t_span, const double *x, const double *s,
    const std::vector<double> &f_before, const std::vector<double> &f_scale,
    const std::vector<std::size_t> &f_terms) {
    held::HeldEventRootTau out;
    const auto nc = static_cast<std::size_t>(sens_.n_total);
    const auto n = static_cast<std::size_t>(n_);
    out.tau.assign(nc, 0.0);
    if (roots_ == nullptr || nc == 0)
        return out;
    const auto &compiled = roots_->event_roots;
    const auto root = std::find_if(compiled.begin(), compiled.end(),
                                   [&](const auto &er) { return er.event_idx == event_idx; });
    if (root == compiled.end())
        return out;
    const auto at = static_cast<std::size_t>(root - compiled.begin());
    restore_nominal();
    out.reads_state = plan_.event_roots[at].reads_state;
    if (!root->has_residual || root->residual_id < 0) {
        const std::vector<double> xm(x, x + n);
        std::vector<std::vector<double>> sm;
        for (std::size_t c = 0; c < nc; ++c)
            sm.emplace_back(s + c * n, s + (c + 1) * n);
        std::vector<double> tau;
        if (impl_.state_trigger_dtstar(event_idx, t, n_, xm, f_before, sm, sens_, tau) &&
            tau.size() == nc)
            out.tau = std::move(tau);
        return out;
    }
    const HeldEventRoot &planned = plan_.event_roots[at];
    // A difference over a step is no partial.
    if (planned.has_steps && !(planned.grad_complete && planned.gp_complete)) {
        find_event_tau(event_idx, t, t_span, x, s, f_before, out);
        return out;
    }
    impl_.sync_model_at(t, x, n_);
    const double residual = impl_.model.evaluator().evaluate(root->residual_id);
    const TriggerPartials g = trigger_partials(at, t, x);
    const crossing::Sum gdot =
        crossing::sparse_dot_plus_scaled(g.species, g.gx, f_before, f_scale, f_terms, g.gt);
    const double tol_g = held_state_tol_g(solver_.tol, x, g.species, g.gx);
    const double to_go = std::fabs(residual) / std::fabs(gdot.value);
    // Where the residual is flat, or stands off 0 though the trigger has just turned.
    const double close = held::kHeldOrderBand * tol_g / std::fabs(gdot.value) +
                         kSameTurn * std::max(std::fabs(t), t_span);
    if (gdot.terms == 0 || to_go > close ||
        (planned.has_steps && steps_before(root->residual_id, t, x, f_before, residual, gdot.value,
                                           std::min(2.0 * close, t_span)))) {
        find_event_tau(event_idx, t, t_span, x, s, f_before, out);
        return out;
    }
    out.grazing =
        crossing::zero_to_within_rounding(gdot) ||
        (out.reads_state && tol_g > 0.0 && std::fabs(gdot.value) * std::max(t_span, 1.0) <= tol_g);
    if (!out.grazing && std::fabs(gdot.value) > 0.0)
        out.sigma_t = tol_g / std::fabs(gdot.value);
    if (!out.grazing)
        out.away = to_go;
    for (std::size_t j = 0; j < nc; ++j) {
        const crossing::Sum moves = crossing::sparse_dot_plus(g.species, g.gx, s + j * n, g.gp[j]);
        if (!out.grazing)
            out.tau[j] = -moves.value / gdot.value;
        else if (moves.terms > 0 && !crossing::zero_to_within_rounding(moves))
            out.tau[j] = std::numeric_limits<double>::quiet_NaN();
    }
    return out;
}

bool CvodeSimulator::Impl::HeldColumnsHost::is_the_same(int j, const std::vector<double> &x,
                                                        const std::vector<double> &x_after,
                                                        const double *s,
                                                        const std::vector<double> &s_after) const {
    const sunrealtype *atol_s = N_VGetArrayPointer(sens_.abstolS.arr[j]);
    const double band = held::kHeldRestBand * std::sqrt(static_cast<double>(x.size()));
    const auto larger = [](double a, double b) { return std::max(std::fabs(a), std::fabs(b)); };
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double of_x = solver_.tol.at(i, larger(x[i], x_after[i]));
        const double of_s = solver_.tol.rtol * larger(s[i], s_after[i]) + atol_s[i];
        if (!(std::fabs(x_after[i] - x[i]) <= band * of_x) ||
            !(std::fabs(s_after[i] - s[i]) <= band * of_s))
            return false;
    }
    return true;
}

void CvodeSimulator::Impl::HeldColumnsHost::move_by_error(int j, std::vector<double> &x,
                                                          double *s) const {
    const sunrealtype *atol_s = N_VGetArrayPointer(sens_.abstolS.arr[j]);
    const double band = held::kHeldRestBand * std::sqrt(static_cast<double>(x.size()));
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double part = band * held::part_of_its_own(i);
        x[i] += part * solver_.tol.at(i, x[i]);
        s[i] += part * (solver_.tol.rtol * std::fabs(s[i]) + atol_s[i]);
    }
}

// Whether a residual that is `residual` at (t, x) and goes at the speed `gdot` was elsewhere than
// that puts it a time `back` before: `piecewise(X, Y < 0.6, 0) - 2` jumps as Y passes 0.6, and may
// land as near 0 as it comes to where it crosses.
bool CvodeSimulator::Impl::HeldColumnsHost::steps_before(int residual_id, double t, const double *x,
                                                         const std::vector<double> &f,
                                                         double residual, double gdot,
                                                         double back) {
    std::vector<double> before(x, x + n_);
    for (std::size_t j = 0; j < before.size(); ++j)
        before[j] -= back * f[j];
    impl_.sync_model_at(t - back, before.data(), n_);
    const double was = impl_.model.evaluator().evaluate(residual_id);
    impl_.sync_model_at(t, x, n_);
    return !(std::fabs(residual - was - back * gdot) <= back * std::fabs(gdot));
}

// An event's trigger read along the flows from (t, x), with the state and a parameter moved.
class CvodeSimulator::Impl::HeldColumnsHost::MovedTrigger {
  public:
    MovedTrigger(HeldColumnsHost &host, int event_idx, double t, const double *x,
                 const std::vector<double> &f)
        : host_(host), t_(t), x_(x), f_(f), at_(f.size()),
          trigger_(
              host.impl_.model.events()[static_cast<std::size_t>(event_idx)].trigger_expr_idx) {
        host_.impl_.model.expression_support(trigger_, &species_, &params_);
        if (!host_.impl_.model.uses_rateof()) {
            const NetworkModel::ReadPlan &reads = host_.impl_.model.kept_read_plan({trigger_});
            reads_ = reads.full ? nullptr : &reads;
        }
    }
    ~MovedTrigger() { host_.impl_.sync_model_at(t_, x_, host_.n_); }
    MovedTrigger(const MovedTrigger &) = delete;
    MovedTrigger &operator=(const MovedTrigger &) = delete;

    const std::vector<int> &species() const { return species_; }
    // Those the solver steps, and so has an error in: not one that only events set, which may
    // stand on a step for good (`floor(X) >= floor(N)`).
    std::vector<int> stepped_species() const {
        std::vector<char> stepped(at_.size(), 0);
        for (const StoichEntry &e : host_.impl_.model.stoichiometry())
            if (e.species_index >= 1 && static_cast<std::size_t>(e.species_index) <= at_.size())
                stepped[static_cast<std::size_t>(e.species_index - 1)] = 1;
        std::vector<int> out;
        for (const int j : species_)
            if (stepped[static_cast<std::size_t>(j)] != 0 &&
                !host_.impl_.model.species()[static_cast<std::size_t>(j)].fixed)
                out.push_back(j);
        return out;
    }
    bool reads_parameter(int idx) const {
        return std::find(params_.begin(), params_.end(), idx) != params_.end();
    }

    // Moves the state by `by` times `along` (none of it where null) and parameter `idx` by `by`
    // (none where < 0, or where the trigger does not read it).
    held::TurnSearch::Holds moved(const double *along, int parameter) {
        const int idx = parameter >= 0 && reads_parameter(parameter) ? parameter : -1;
        return [this, along, idx](double by, double dt) {
            for (std::size_t j = 0; j < at_.size(); ++j)
                at_[j] = x_[j] + dt * f_[j] + (along == nullptr ? 0.0 : by * along[j]);
            if (idx >= 0) {
                host_.parameter(idx) += by;
                host_.follow_parameter(idx);
            }
            if (idx < 0 && reads_ != nullptr) {
                auto &species = const_cast<std::vector<Species> &>(host_.impl_.model.species());
                for (std::size_t j = 0; j < at_.size(); ++j)
                    species[j].concentration = at_[j];
                host_.impl_.model.evaluate_read_plan(t_ + dt, at_.data(), *reads_, false);
            } else {
                host_.impl_.sync_model_at(t_ + dt, at_.data(), host_.n_);
            }
            const bool holds = host_.impl_.model.evaluator().evaluate(trigger_) > 0.5;
            if (idx >= 0)
                host_.restore_nominal();
            return holds;
        };
    }

  private:
    HeldColumnsHost &host_;
    const double t_;
    const double *x_;
    const std::vector<double> &f_;
    std::vector<double> at_;
    const int trigger_;
    std::vector<int> species_;
    std::vector<int> params_;
    // What to refresh to read the trigger at a state; null where it takes the whole model.
    const NetworkModel::ReadPlan *reads_ = nullptr;
};

void CvodeSimulator::Impl::HeldColumnsHost::find_event_tau(int event_idx, double t, double t_span,
                                                           const double *x, const double *s,
                                                           const std::vector<double> &f,
                                                           held::HeldEventRootTau &out) {
    out.searched = true;
    MovedTrigger trigger(*this, event_idx, t, x, f);
    const double reach = std::max(t_span, 1.0);
    const held::TurnSearch search(t, reach);
    const std::optional<double> away = search.find(trigger.moved(nullptr, -1), 0.0, 0.0);
    if (away.has_value()) {
        out.sigma_t = spread_of_turn(trigger, search, *away, reach, x);
        out.away = std::fabs(*away);
    }
    // A turn further off than the solver's error puts it is another one: the event fired at
    // an instant where its trigger stopped holding and held again, as `(time % 4)*X > 0` does.
    out.grazing =
        !away.has_value() || out.sigma_t >= reach ||
        out.away > held::kHeldOrderBand * out.sigma_t + kSameTurn * std::max(std::fabs(t), t_span);
    int largest = -1;
    for (const int j : trigger.species())
        if (largest < 0 || std::fabs(x[j]) > std::fabs(x[largest]))
            largest = j;
    const double many = largest < 0 ? 0.0 : std::fabs(x[largest]);
    // How far the turn moves with all of the largest species: a rounding of that species is a
    // rounding of the time, beside the clock's own. Looked for where a column needs it.
    std::optional<double> all_of_it;
    for (std::size_t c = 0; c < out.tau.size(); ++c) {
        const double *column = s + c * static_cast<std::size_t>(n_);
        const int idx = c < static_cast<std::size_t>(sens_.n_p) ? sens_.param_indices[c] : -1;
        // How far to move them for 1e-5 of the size of each thing that moves.
        double longest = 0.0;
        double shortest = std::numeric_limits<double>::infinity();
        const auto moves = [&](double size) {
            longest = std::max(longest, 1e-5 * size);
            shortest = std::min(shortest, 1e-5 * size);
        };
        const bool by_parameter = idx >= 0 && trigger.reads_parameter(idx);
        if (by_parameter)
            moves(parameter(idx) != 0.0 ? std::fabs(parameter(idx)) : 1.0);
        for (const int j : trigger.species())
            if (column[j] != 0.0)
                moves((x[j] != 0.0 ? std::fabs(x[j]) : 1.0) / std::fabs(column[j]));
        if (longest == 0.0)
            continue;
        if (out.grazing) {
            out.tau[c] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        // 1e-5 of one cell is lost in the rounding of 1e9 of another kind that the trigger adds
        // it to: the turn shifts by a few roundings of the time, or not twice alike. So what
        // moves the most is then moved by that share of a millionth of the many.
        double most = by_parameter ? 1.0 : 0.0;
        for (const int j : trigger.species())
            most = std::max(most, std::fabs(column[j]));
        const double further = most > 0.0 ? 1e-5 * 1e-6 * many / most : 0.0;
        // It may count for a thousandth of what the many do, as in `S + 1e-3*R`.
        const bool beside_many = 1e3 * further > longest;
        if (beside_many && !all_of_it.has_value()) {
            std::vector<double> one(static_cast<std::size_t>(n_), 0.0);
            one[static_cast<std::size_t>(largest)] = many;
            all_of_it = std::fabs(
                search.speed(trigger.moved(one.data(), -1), *away, 1e-5, 1e-9, 0.0).value_or(0.0));
        }
        const double lasts = beside_many ? *all_of_it : 0.0;
        const double grain = std::numeric_limits<double>::epsilon() * lasts;
        const held::TurnSearch::Holds moved = trigger.moved(column, idx);
        std::optional<double> tau = search.speed(moved, *away, longest, 1e-4 * shortest, grain);
        if (further > longest &&
            !(tau.has_value() &&
              std::fabs(*tau) * longest > 1e-11 * std::max({std::fabs(t), 1.0, lasts}))) {
            const std::optional<double> clear = search.speed(moved, *away, further, longest, grain);
            tau = clear.has_value() ? clear : tau;
        }
        out.tau[c] = tau.value_or(std::numeric_limits<double>::quiet_NaN());
    }
}

std::vector<double>
CvodeSimulator::Impl::HeldColumnsHost::stepping_event_tau(int event_idx, double t, double t_span,
                                                          const double *x, const double *s,
                                                          const std::vector<double> &f_before) {
    held::HeldEventRootTau found;
    found.tau.assign(static_cast<std::size_t>(sens_.n_total), 0.0);
    find_event_tau(event_idx, t, t_span, x, s, f_before, found);
    std::vector<int> no_tau;
    for (std::size_t c = 0; c < found.tau.size(); ++c)
        if (!std::isfinite(found.tau[c]))
            no_tau.push_back(static_cast<int>(c));
    if (!no_tau.empty())
        refuse_columns(t, {}, no_tau, {{event_idx}, {}});
    return found.tau;
}

// How far the solver's error can have moved the turn: the root mean square over eight ways round
// for the errors of the species, which is that of their separate shifts for up to eight of them.
double CvodeSimulator::Impl::HeldColumnsHost::spread_of_turn(MovedTrigger &trigger,
                                                             const held::TurnSearch &search,
                                                             double away, double reach,
                                                             const double *x) const {
    const std::vector<int> species = trigger.stepped_species();
    std::size_t ways = 1;
    while (ways < species.size() && ways < 8)
        ways *= 2;
    std::vector<double> error(static_cast<std::size_t>(n_), 0.0);
    double sum_sq = 0.0;
    for (std::size_t way = 0; way < ways && !species.empty(); ++way) {
        for (std::size_t k = 0; k < species.size(); ++k) {
            const auto j = static_cast<std::size_t>(species[k]);
            const std::size_t both = way & k;
            const bool down = ((both ^ (both >> 1) ^ (both >> 2)) & 1U) != 0;
            const double size = solver_.tol.at(j, x[j]);
            error[j] = down ? -size : size;
        }
        const std::optional<double> turn = search.find(trigger.moved(error.data(), -1), 1.0, away);
        const double shift = turn.has_value() ? *turn - away : reach;
        sum_sq += shift * shift;
    }
    return std::sqrt(sum_sq / static_cast<double>(ways));
}

// ─── The derivative of what an event assigns ────────────────────────────────

// About the state and the branches the fire's values were read at, which the model is left off
// until restore(). Differences across that point, as run() takes them (issues #767, #915), say
// whether the value is smooth there, and dual numbers give the derivative itself where they can
// (issue #2096). `X = p` came back 1.0000000000437586 for 1 from the difference alone, at every
// tolerance.
class CvodeSimulator::Impl::HeldColumnsHost::FireDerivative {
  public:
    FireDerivative(HeldColumnsHost &host, const Event &event, const held::HeldEventFireInfo &info,
                   double t)
        : host_(host), model_(host.impl_.model), event_(event), info_(info), t_(t),
          x_(info.x_at_read) {
        host_.restore_nominal();
        if (!info.b_at_read.empty() && info.b_at_read.size() == host_.branches_.size())
            model_.set_branch_values(info.b_at_read);
        sync(t_);
    }

    // Puts the model back on the run's own values, at the state the fire read.
    void restore() {
        host_.restore_nominal();
        host_.impl_.sync_model_at(t_, info_.x_at_read.data(), host_.n_);
    }

    // The assignments to differentiate, one to a species: the last where an event assigns
    // one twice, in the first one's place.
    std::vector<std::size_t> assignments() const;

    // Row `r` of `out`: assignment `a`.
    void add_row(std::size_t r, std::size_t a, const std::vector<char> &assigned_before,
                 const std::vector<char> &species_moves, bool any_tau_moves, crossing::Fire &out);

  private:
    // The value being differentiated, with the largest of it and of everything it reads.
    struct Value {
        int species;
        int expr;
        double here;
        double reach;
    };
    // A difference of it, and whether the value is smooth across the step.
    struct Difference {
        double d;
        bool smooth;
    };

    double evaluate(const Value &v) { return model_.evaluator().evaluate(v.expr); }
    // The model at the read state, at time `t`.
    void sync(double t);
    void sync_moved_parameter(int idx) {
        sync(t_);
        host_.follow_parameter(idx);
        sync(t_);
    }
    Difference difference(const Value &v, const std::function<double(double)> &value_at, double h,
                          double moved, bool check, bool widen) const;
    // `d`, with the exact derivative in place of the difference where there is one.
    Difference exact(const Value &v, Difference d, NetworkModel::DualDirection along, int idx,
                     double h) const;
    Difference in_species(const Value &v, int j, bool check);
    Difference in_parameter(const Value &v, int idx);
    Difference in_time(const Value &v);
    // The parameters `expr` reads through the volume of a species given as an amount.
    void add_volumes(int expr, std::unordered_set<int> &parameters) const;

    void refuse_a_second_resize(std::size_t a, const std::vector<char> &assigned_before);
    [[noreturn]] void refuse_not_smooth(const Value &v, const std::string &in);

    HeldColumnsHost &host_;
    NetworkModel &model_;
    const Event &event_;
    const held::HeldEventFireInfo &info_;
    const double t_;
    // The read state, one species moved at a time.
    std::vector<double> x_;
};

void CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::sync(double t) {
    host_.impl_.sync_model_at(t, x_.data(), host_.n_);
}

std::vector<std::size_t>
CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::assignments() const {
    std::vector<std::size_t> order;
    std::vector<int> row_of(static_cast<std::size_t>(host_.n_), -1);
    for (std::size_t a = 0; a < event_.assignments.size(); ++a) {
        const int k = event_.assignments[a].first;
        if (k < 0 || k >= host_.n_)
            continue;
        int &row = row_of[static_cast<std::size_t>(k)];
        if (row >= 0) {
            order[static_cast<std::size_t>(row)] = a;
        } else {
            row = static_cast<int>(order.size());
            order.push_back(a);
        }
    }
    return order;
}

// A resize's rescale was formed from the compartment's size before and after the fire (issue
// #936). Its expression reads the same value only when no earlier fire of the batch moved
// that size or what the new size reads; the derivative of the composition is not implemented.
void CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::refuse_a_second_resize(
    std::size_t a, const std::vector<char> &assigned_before) {
    if (!is_resize_rescale(event_, a) || a >= info_.values.size())
        return;
    const auto [k, expr] = event_.assignments[a];
    bool moved = false;
    if (info_.from_trigger_time) {
        std::vector<int> reads;
        const bool own = event_.assignment_rescale_base[a] >= 0;
        model_.expression_support(own ? event_.assignment_rescale_size_expr[a] : expr, &reads,
                                  nullptr);
        for (int j : reads)
            if (j >= 0 && j < host_.n_ && static_cast<std::size_t>(j) < assigned_before.size() &&
                assigned_before[static_cast<std::size_t>(j)] != 0 && (own || j != k))
                moved = true;
    }
    const double now = model_.evaluator().evaluate(expr);
    const double was = info_.values[a];
    if (!moved && std::fabs(now - was) <= 1e-9 * std::max({1.0, std::fabs(was), std::fabs(now)}))
        return;
    restore();
    const std::string id = event_.id.empty() ? std::to_string(info_.event_idx) : event_.id;
    throw SensitivityUnsupported(
        "Forward sensitivity (held engine): event '" + id +
        "' resizes a compartment after an earlier same-instant held event "
        "changed the compartment's size or what its new size reads, and the "
        "derivative of that composition is not implemented. The trajectory itself "
        "is unaffected; run without sensitivities, or give the events different "
        "times.");
}

void CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::refuse_not_smooth(
    const Value &v, const std::string &in) {
    restore();
    throw SensitivityRefusedForParameters(
        "Forward sensitivity: the value event '" + event_.id + "' assigns to '" +
        model_.species()[static_cast<std::size_t>(v.species)].name +
        "' at t=" + std::to_string(t_) + " is not smooth in " + in +
        " where it is read: it steps, bends or turns within a part in a million of "
        "that point, is not finite there, or rounds by more than a part in 1e3 of "
        "what it moves by there, so the derivative the sensitivity needs is not "
        "defined, or is not what a difference across it gives. Move the step away "
        "from the event, or drop the parameters that reach it from "
        "sensitivity_params.");
}

// `value_at(offset)` evaluates the value with what is moved, of size `moved`, that far off.
// Without `check` it is taken as smooth, unread.
CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::Difference
CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::difference(
    const Value &v, const std::function<double(double)> &value_at, double h, double moved,
    bool check, bool widen) const {
    const double hi = value_at(h);
    const double lo = value_at(-h);
    double d = (hi - lo) / (2.0 * h);
    const bool smooth = !check || smooth_across(value_at, h, lo, v.here, hi, v.reach, moved);
    if (widen) {
        const double size = std::max(std::fabs(hi), std::fabs(lo));
        double rounding = 2.0 * std::numeric_limits<double>::epsilon() * size / h;
        widen_difference(value_at, h, v.here, size, d, rounding);
    }
    return {finite_or_zero(d), smooth};
}

// The parameters stand at the run's own values, and the state is read from x_. The dual evaluation
// has to give the value that the run assigned, and a derivative as near the difference as the test
// for smoothness asks of the value: where it does not, it left out something that the difference
// saw, which then stands.
CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::Difference
CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::exact(const Value &v, Difference d,
                                                             NetworkModel::DualDirection along,
                                                             int idx, double h) const {
    double value = 0.0;
    double slope = 0.0;
    if (!d.smooth ||
        !model_.dual_expression_derivative(v.expr, t_, x_.data(), along, idx, &value, &slope))
        return d;
    const double eps = std::numeric_limits<double>::epsilon();
    const double rounding = 16.0 * eps * v.reach;
    const double apart = kAssignedSmoothRelTol * std::max(std::fabs(slope), std::fabs(d.d));
    if (std::fabs(value - v.here) <= rounding && std::fabs(slope - d.d) <= apart + rounding / h)
        d.d = slope;
    return d;
}

CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::Difference
CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::in_species(const Value &v, int j,
                                                                  bool check) {
    double &xj = x_[static_cast<std::size_t>(j)];
    const double was = xj;
    const auto value_at = [&](double offset) {
        xj = was + offset;
        sync(t_);
        return evaluate(v);
    };
    const double h = difference_step(was, kAssignedDifferenceStep);
    const Difference d = difference(v, value_at, h, std::fabs(was), check, /*widen=*/true);
    xj = was;
    return exact(v, d, NetworkModel::DualDirection::Species, j, h);
}

CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::Difference
CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::in_parameter(const Value &v, int idx) {
    const double was = host_.parameter(idx);
    const auto value_at = [&](double offset) {
        host_.parameter(idx) = was + offset;
        sync_moved_parameter(idx);
        return evaluate(v);
    };
    const double h = difference_step(was, kAssignedDifferenceStep);
    const Difference d = difference(v, value_at, h, std::fabs(was), /*check=*/true, /*widen=*/true);
    host_.parameter(idx) = was;
    sync_moved_parameter(idx);
    return exact(v, d, NetworkModel::DualDirection::Parameter, idx, h);
}

CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::Difference
CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::in_time(const Value &v) {
    const auto value_at = [&](double offset) {
        sync(t_ + offset);
        return evaluate(v);
    };
    const double h = std::max(kAssignedDifferenceStep * std::fabs(t_), 1e-12);
    const Difference d = difference(v, value_at, h, std::fabs(t_), /*check=*/true, /*widen=*/false);
    sync(t_);
    return exact(v, d, NetworkModel::DualDirection::Time, 0, h);
}

// The state is a concentration, and an observable of a species given as an amount is that
// times the compartment's volume, which the expression does not name: `X = A` read dX/dV as
// d[A]/dV alone.
void CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::add_volumes(
    int expr, std::unordered_set<int> &parameters) const {
    const NetworkModel::ReadPlan &reads = model_.kept_read_plan({expr});
    const auto &species = model_.species();
    const auto add = [&](const Observable &observable) {
        for (const auto &entry : observable.entries) {
            const auto j = static_cast<std::size_t>(entry.species_index - 1);
            if (entry.species_index < 1 || j >= species.size() || !species[j].amount_valued)
                continue;
            const int volume = species[j].volume_param_idx0;
            if (volume < 0 || !parameters.insert(volume).second)
                continue;
            const Parameter &p = model_.parameters()[static_cast<std::size_t>(volume)];
            if (p.is_expression && p.evaluator_id >= 0) {
                std::vector<int> behind;
                model_.expression_support(p.evaluator_id, nullptr, &behind);
                parameters.insert(behind.begin(), behind.end());
            }
        }
    };
    if (reads.full) {
        for (const Observable &observable : model_.observables())
            add(observable);
    } else {
        for (const int j : reads.observables)
            add(model_.observables()[static_cast<std::size_t>(j)]);
    }
}

void CvodeSimulator::Impl::HeldColumnsHost::FireDerivative::add_row(
    std::size_t r, std::size_t a, const std::vector<char> &assigned_before,
    const std::vector<char> &species_moves, bool any_tau_moves, crossing::Fire &out) {
    const auto [k, expr] = event_.assignments[a];
    out.rows.push_back(static_cast<std::size_t>(k));
    refuse_a_second_resize(a, assigned_before);

    std::vector<int> reads, reads_parameters;
    model_.expression_support(expr, &reads, &reads_parameters);
    std::unordered_set<int> has_parameter(reads_parameters.begin(), reads_parameters.end());
    add_volumes(expr, has_parameter);
    Value v{k, expr, model_.evaluator().evaluate(expr), 0.0};
    v.reach = std::fabs(v.here);
    for (int j : reads)
        v.reach = std::max(v.reach, std::fabs(x_[static_cast<std::size_t>(j)]));
    for (int idx : reads_parameters)
        v.reach = std::max(v.reach, std::fabs(host_.parameter(idx)));

    for (int j : reads) {
        if (j < 0 || j >= host_.n_)
            continue;
        const auto uj = static_cast<std::size_t>(j);
        // Smoothness matters only where a column carries something through the species.
        const Difference d =
            in_species(v, j, /*check=*/uj >= species_moves.size() || species_moves[uj] != 0);
        if (!d.smooth)
            refuse_not_smooth(v, "the species '" + model_.species()[uj].name + "'");
        out.h_x[r * static_cast<std::size_t>(host_.n_) + uj] = d.d;
    }
    sync(t_);
    for (std::size_t col = 0; col < static_cast<std::size_t>(host_.sens_.n_p); ++col) {
        const int idx = host_.sens_.param_indices[col];
        if (has_parameter.count(idx) == 0)
            continue;
        const Difference d = in_parameter(v, idx);
        if (!d.smooth)
            refuse_not_smooth(v, "the parameter '" +
                                     model_.parameters()[static_cast<std::size_t>(idx)].name + "'");
        out.h_p[r * static_cast<std::size_t>(host_.sens_.n_total) + col] = d.d;
    }
    sync(t_);
    // Only where a column moves the time the event fires at.
    if (any_tau_moves) {
        const Difference d = in_time(v);
        if (!d.smooth)
            refuse_not_smooth(v, "the time");
        out.h_t[r] = d.d;
    }
}

void CvodeSimulator::Impl::HeldColumnsHost::build_event_fire_jacobian(
    double t, const held::HeldEventFireInfo &info, const std::vector<char> &assigned_before,
    const std::vector<char> &species_moves, bool any_tau_moves, crossing::Fire &out) {
    out = {};
    out.reads_trigger_time = info.from_trigger_time;
    // Where the fire's values were read at its trigger, the sensitivities they read are
    // those the last fire before that read left.
    out.armed_by = info.from_trigger_time ? info.read_after : info.armed_by;
    out.priority = info.priority;
    const auto &events = impl_.model.events();
    if (info.event_idx < 0 || static_cast<std::size_t>(info.event_idx) >= events.size())
        return;
    FireDerivative fire(*this, events[static_cast<std::size_t>(info.event_idx)], info, t);
    const std::vector<std::size_t> assignments = fire.assignments();
    const std::size_t m = assignments.size();
    out.rows.reserve(m);
    out.h_x.assign(m * static_cast<std::size_t>(n_), 0.0);
    out.h_p.assign(m * static_cast<std::size_t>(sens_.n_total), 0.0);
    out.h_t.assign(m, 0.0);
    for (std::size_t r = 0; r < m; ++r)
        fire.add_row(r, assignments[r], assigned_before, species_moves, any_tau_moves, out);
    fire.restore();
}

// ─── An event's writes, triggers and priority, tried out for the order tests ─

void CvodeSimulator::Impl::HeldColumnsHost::eval_event_apply(double t,
                                                             const std::vector<double> &x_read,
                                                             int event_idx,
                                                             std::vector<double> &x_target) {
    const auto &events = impl_.model.events();
    if (event_idx < 0 || static_cast<std::size_t>(event_idx) >= events.size())
        return;
    restore_nominal();
    impl_.sync_model_at(t, x_read.data(), n_);
    const auto &assignments = events[static_cast<std::size_t>(event_idx)].assignments;
    // Every value is read before any is written: `x_target` may be `x_read`.
    std::vector<double> values;
    values.reserve(assignments.size());
    for (const auto &assignment : assignments)
        values.push_back(impl_.model.evaluator().evaluate(assignment.second));
    for (std::size_t a = 0; a < assignments.size(); ++a) {
        const int k = assignments[a].first;
        if (k >= 0 && k < n_)
            x_target[static_cast<std::size_t>(k)] = values[a];
    }
}

void CvodeSimulator::Impl::HeldColumnsHost::eval_event_triggers(double t,
                                                                const std::vector<double> &x,
                                                                std::vector<char> &truths) {
    const auto &events = impl_.model.events();
    truths.assign(events.size(), 0);
    if (events.empty())
        return;
    restore_nominal();
    impl_.sync_model_at(t, x.data(), n_);
    auto &eval = impl_.model.evaluator();
    for (std::size_t ei = 0; ei < events.size(); ++ei) {
        if (events[ei].trigger_expr_idx >= 0)
            truths[ei] = eval.evaluate(events[ei].trigger_expr_idx) > 0.5 ? 1 : 0;
    }
}

bool CvodeSimulator::Impl::HeldColumnsHost::events_move_triggers() {
    if (!events_move_triggers_.has_value()) {
        const auto &events = impl_.model.events();
        std::vector<char> written(static_cast<std::size_t>(n_), 0);
        for (const Event &ev : events)
            for (const auto &assignment : ev.assignments)
                if (assignment.first >= 0 && assignment.first < n_)
                    written[static_cast<std::size_t>(assignment.first)] = 1;
        events_move_triggers_ = std::any_of(events.begin(), events.end(), [&](const Event &ev) {
            std::vector<int> reads;
            if (ev.trigger_expr_idx >= 0)
                impl_.model.expression_support(ev.trigger_expr_idx, &reads, nullptr);
            return std::any_of(reads.begin(), reads.end(),
                               [&](int i) { return written[static_cast<std::size_t>(i)] != 0; });
        });
    }
    return *events_move_triggers_;
}

const held::ColumnsHost::Flags &CvodeSimulator::Impl::HeldColumnsHost::flags_of(int event) {
    const auto asked = flags_.find(event);
    return asked != flags_.end() ? asked->second
                                 : flags_.emplace(event, find_flags(event)).first->second;
}

held::ColumnsHost::Flags CvodeSimulator::Impl::HeldColumnsHost::find_flags(int event) const {
    const NetworkModel &model = impl_.model;
    const auto &events = model.events();
    const auto read_by = [&](int expr) {
        std::vector<int> species;
        if (expr >= 0)
            model.expression_support(expr, &species, nullptr);
        return species;
    };
    // The species event `ei` waits for to cross a level, -1 where it waits for anything else.
    const auto waits_for = [&](std::size_t ei) {
        const std::vector<int> reads = read_by(events[ei].trigger_expr_idx);
        const bool one = reads.size() == 1 && !model.event_trigger_reads_time(static_cast<int>(ei));
        return one ? reads.front() : -1;
    };
    const int level_of = waits_for(static_cast<std::size_t>(event));
    if (level_of < 0)
        return {};
    // The events that write each species, where they all wait for that one.
    std::map<int, std::vector<int>> writers;
    std::set<int> written_elsewhere;
    for (std::size_t ei = 0; ei < events.size(); ++ei) {
        const bool of_its_kind = waits_for(ei) == level_of;
        for (const auto &[species, value] : events[ei].assignments)
            if (of_its_kind)
                writers[species].push_back(static_cast<int>(ei));
            else
                written_elsewhere.insert(species);
    }
    const auto is_flag = [&](int i) {
        return writers.count(i) != 0 && written_elsewhere.count(i) == 0;
    };
    const auto reads_a_flag = [&](int expr) {
        const std::vector<int> reads = read_by(expr);
        return std::any_of(reads.begin(), reads.end(), is_flag);
    };
    Flags flags;
    for (const auto &[species, value] : events[static_cast<std::size_t>(event)].assignments) {
        if (!is_flag(species))
            return {};
        flags.writers.push_back(writers[species]);
    }
    for (const Event &ev : events)
        if (reads_a_flag(ev.trigger_expr_idx) || reads_a_flag(ev.delay_expr_idx) ||
            reads_a_flag(ev.priority_expr_idx) ||
            std::any_of(ev.assignments.begin(), ev.assignments.end(),
                        [&](const auto &writes) { return reads_a_flag(writes.second); }))
            return {};
    for (int r = 0; r < model.n_reactions(); ++r) {
        std::vector<int> reads;
        bool time = false;
        if (!model.ode_rate_support(r, reads, time))
            return {};
        if (std::any_of(reads.begin(), reads.end(), is_flag) &&
            (time || !std::all_of(reads.begin(), reads.end(),
                                  [&](int i) { return i == level_of || is_flag(i); })))
            return {};
    }
    flags.species = level_of;
    return flags;
}

double CvodeSimulator::Impl::HeldColumnsHost::eval_event_priority(double t,
                                                                  const std::vector<double> &x,
                                                                  int event_idx) {
    const auto &events = impl_.model.events();
    if (event_idx < 0 || static_cast<std::size_t>(event_idx) >= events.size())
        return 0.0;
    const Event &event = events[static_cast<std::size_t>(event_idx)];
    if (event.priority_expr_idx < 0)
        return static_cast<double>(event.priority);
    restore_nominal();
    impl_.sync_model_at(t, x.data(), n_);
    return impl_.model.evaluator().evaluate(event.priority_expr_idx);
}

} // namespace bngsim
