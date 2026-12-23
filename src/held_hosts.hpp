// What held::run asks of the model during a run: one host for a plain run and one for a
// run that carries forward-sensitivity columns.

#pragma once

#include "held_engine.hpp"
#include "held_events.hpp"
#include "held_roots.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace bngsim {

// The held loop's host on the warm path: rows by WarmRows, as run_warm records
// them, the branch slots by NetworkModel::set_branch_values, rooted surface
// evaluation and G9/D8/D16/slide/rest refusals.
class CvodeSimulator::Impl::HeldHost final : public held::Host {
  public:
    HeldHost(Impl &impl, WarmCache &w, WarmRows &rows, const WarmSettings &s, const HeldPlan &plan,
             WallClockBudget &budget, HeldRootRuntime *roots, HeldEventRuntime *events)
        : impl_(impl), w_(w), rows_(rows), s_(s), plan_(plan), branches_(plan.branches),
          budget_(budget), roots_(roots), events_(events),
          row_(static_cast<std::size_t>(impl.model.n_species())) {
        if (roots_ != nullptr)
            roots_->branches = &branches_;
    }

    const std::vector<double> *branches_ptr() const { return &branches_; }

    void flip(const std::vector<HeldFlip> &flips) override {
        set_held_branches(impl_.model, branches_, flips);
        flipped_ = flips;
        has_flipped_ = true;
    }

    double branch(int slot) const override { return held_branch(branches_, slot); }

    void row_branches(const std::vector<HeldFlip> &flips) override {
        set_held_branches(impl_.model, branches_, flips);
    }

    // A row is recorded from a copy: its assignment-rule copy-back must not
    // reach the state a restart is handed. The copy is the last row, which
    // the model is left at.
    void row(int i, double t, const double *x, const double * /*s*/) override {
        std::copy(x, x + row_.size(), row_.begin());
        const double *fvals = rows_.outputs(t, row_.data());
        if (i > 0)
            impl_.note_roundoff_row(w_.cvode_mem, i, t);
        rows_.record(i, t, row_.data(), fvals, i > 0);
    }

    void in_band(double t_now, double t, const double *x) override {
        // A view of x: N_VDestroy leaves the data of a vector it did not make.
        NVectorGuard v(N_VMake_Serial(static_cast<sunindextype>(row_.size()),
                                      const_cast<double *>(x), w_.ctx));
        refuse_an_output_inside_the_roundoff(impl_.model, t_now, v, t, s_.rtol, s_.atol,
                                             *s_.atol_v);
    }

    void require_finite(double t, const double *x, const double *f,
                        const double * /*fs*/) override {
        // Check D8 refusals first so the exact offending switch is named (PR #2302).
        const int n = impl_.model.n_species();
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(f[i]) || !std::isfinite(x[i])) {
                ok = false;
                break;
            }
        }
        if (!ok && roots_ != nullptr && !roots_->roots.empty()) {
            maybe_refuse_d8_branch(impl_.model, roots_, branches_, t, x);
        }
        require_finite_on_branches(impl_.model, has_flipped_ ? &flipped_ : nullptr, t, x, f,
                                   nullptr, {});
    }

    void require_finite_before(double t, const double *x, const double *f,
                               const std::vector<HeldFlip> &flips) override {
        require_finite_on_branches(impl_.model, &flips, t, x, f, nullptr, {}, true);
    }

    [[noreturn]] void refuse_columns(double, const std::vector<int> &,
                                     const std::vector<int> &) override {
        throw std::logic_error("run_held: a plain run has no columns to refuse");
    }

    bool one_instant(double a, double b) const override { return one_switch_instant(a, b); }

    void tick() override {
        if (budget_.active())
            budget_.check();
    }

    // ── Rooted surface hooks (issue #2055) ──────────────────────────────────

    int n_roots() const override {
        return roots_ != nullptr ? static_cast<int>(roots_->roots.size()) : 0;
    }

    double eval_root(int r, double t, const double *x) override {
        return held_eval_root(impl_.model, roots_, r, t, x);
    }

    void eval_roots(double t, const double *x, std::vector<double> &u) override {
        held_eval_roots(impl_.model, roots_, t, x, u);
    }

    void eval_root_grad(int r, double t, const double *x, std::vector<int> &species,
                        std::vector<double> &gx, double &gt) override {
        held_eval_root_grad(impl_.model, roots_, r, t, x, species, gx, gt);
    }

    double eval_roundn_scale(int r, int slot_idx, double t, const double *x) override {
        return held_eval_roundn_scale(impl_.model, roots_, r, slot_idx, t, x);
    }

    bool update_dependents(double t, const double *x, bool &rhs_changed) override {
        return held_update_dependents(impl_.model, roots_, branches_, t, x, rhs_changed);
    }

    void sync_root_cells(double t, const double *x) override {
        if (roots_ != nullptr)
            roots_->sync_cells(impl_.model, t, x);
    }

    void check_departing_instant_refusals(double t, const double *x,
                                          const HeldInstant &instant) override {
        check_departing_instant_d8(impl_.model, roots_, branches_, t, x, instant);
    }

    void check_departing_refusals(double t, const double *x,
                                  const std::vector<RootHit> &hits) override {
        held_check_departing_refusals(impl_.model, roots_, branches_, t, x, hits);
    }

    void check_rest(double t, double t_prev, double t_end, const double *x,
                    bool from_root) override {
        held_check_rest(impl_.model, roots_, branches_, rest_arrived_, s_.rtol, s_.atol, *s_.atol_v,
                        t, t_prev, t_end, x, from_root);
    }

    [[noreturn]] void refuse_slide(double t, const std::vector<int> &slots) override {
        held_throw_slide(t, slots);
    }

    [[noreturn]] void refuse_branch_not_unique(double t, const std::vector<int> &slots) override {
        held_throw_branch_not_unique(t, slots);
    }

    // ── Events (issue #2056) ────────────────────────────────────────────────

    int n_events() const override { return events_ != nullptr ? events_->n_events() : 0; }

    bool init_events_at_start(double t0, const double *x, std::vector<int> &t0_firing) override {
        return events_ != nullptr && events_->init_at_start(t0, x, t0_firing);
    }

    void finish_events_at_start(double t0, const double *x, bool t0_fired) override {
        if (events_ != nullptr)
            events_->finish_at_start(t0, x, t0_fired);
    }

    double next_pending_event_time() const override {
        return events_ != nullptr ? events_->earliest_pending()
                                  : std::numeric_limits<double>::infinity();
    }

    void on_event_advance(double t_prev, double t_now, const double *x, bool at_output) override {
        if (events_ != nullptr)
            events_->on_advance(t_prev, t_now, x, at_output);
    }

    bool fire_events(double t, double *x, const std::vector<HeldEventStop> &scheduled_stops,
                     const std::vector<RootHit> &root_hits, const std::vector<int> &seed_risers,
                     double root_tol, bool on_crossing,
                     const std::function<void(int)> &on_after_fire, std::vector<int> &fired_events,
                     std::vector<held::HeldEventFireInfo> *fire_records = nullptr) override {
        return events_ != nullptr &&
               events_->fire_events(t, x, scheduled_stops, root_hits, seed_risers, root_tol,
                                    on_crossing, on_after_fire, fired_events, fire_records);
    }

    std::vector<char> read_triggers(double t, const double *x) override {
        return events_ != nullptr ? events_->read_triggers(t, x) : std::vector<char>{};
    }

    void hold_triggers(std::vector<signed char> sides) override {
        if (events_ != nullptr)
            events_->hold_triggers(std::move(sides));
    }

    bool event_moves_schedule(int ei) const override {
        return events_ != nullptr && events_->moves_schedule(ei);
    }

    HeldRescheduleResult reschedule(double t_now, double t_end, const double *x,
                                    const double * /*s*/, const std::vector<int> &fired_events,
                                    bool with_future) override {
        if (!plan_.reschedule_fn)
            return {};
        const int ns = impl_.model.n_species();
        const std::vector<double> state_vec(x, x + ns);
        const std::vector<double> empty_sens;
        return plan_.reschedule_fn(t_now, t_end, state_vec, empty_sens, fired_events, with_future);
    }

    void sync_event_roots() override {
        if (events_ != nullptr)
            events_->sync_event_roots();
    }

    void note_event_on_surface(double t, const double *x, int fired_ei) override {
        if (roots_ == nullptr || roots_->plan->roots.empty())
            return;
        const auto &events = impl_.model.events();
        if (fired_ei < 0 || static_cast<std::size_t>(fired_ei) >= events.size())
            return;
        const auto &assigns = events[static_cast<std::size_t>(fired_ei)].assignments;
        if (assigns.empty())
            return;
        const std::size_t nr = roots_->plan->roots.size();
        if (rest_arrived_.size() != nr)
            rest_arrived_.assign(nr, 0);
        for (std::size_t r = 0; r < nr; ++r) {
            if (rest_arrived_[r] == 0)
                continue;
            const HeldRoot &root = roots_->plan->roots[r];
            bool touches = false;
            for (const HeldPartial &gp : root.gx) {
                for (const auto &asg : assigns) {
                    if (asg.first == gp.species) {
                        touches = true;
                        break;
                    }
                }
                if (touches)
                    break;
            }
            if (!touches)
                continue;
            if (held_eval_root(impl_.model, roots_, static_cast<int>(r), t, x) == 0.0)
                rest_arrived_[r] = 0;
        }
    }

    const double *last_row() const { return row_.data(); }

  private:
    Impl &impl_;
    WarmCache &w_;
    WarmRows &rows_;
    const WarmSettings &s_;
    const HeldPlan &plan_;
    std::vector<double> branches_;
    WallClockBudget &budget_;
    HeldRootRuntime *roots_ = nullptr;
    HeldEventRuntime *events_ = nullptr;
    std::vector<double> row_;
    std::vector<char> rest_arrived_;
    std::vector<HeldFlip> flipped_;
    bool has_flipped_ = false;
};

// The held loop's host in a run with columns: rows as run() records a
// sensitivity run's, the branch slots at the run's nominal point, and the
// refusals.
class CvodeSimulator::Impl::HeldColumnsHost final : public held::Host {
  public:
    HeldColumnsHost(Impl &impl, void *mem, SUNContext ctx, CvodeUserData &data,
                    SensitivityState &sens, Result &result, OutputSensitivities &outputs,
                    const HeldPlan &plan, double rtol, double atol,
                    const std::vector<double> &atol_v, WallClockBudget &budget,
                    std::vector<std::string> columns, HeldRootRuntime *roots = nullptr,
                    HeldEventRuntime *events = nullptr)
        : impl_(impl), mem_(mem), ctx_(ctx), data_(data), sens_(sens), result_(result),
          outputs_(outputs), ar_copyback_(build_assignment_rule_copyback(impl.model)), plan_(plan),
          branches_(plan.branches), rtol_(rtol), atol_(atol), atol_v_(atol_v), budget_(budget),
          columns_(std::move(columns)), roots_(roots), events_(events), n_(impl.model.n_species()),
          row_(static_cast<std::size_t>(n_)),
          obs_buf_(static_cast<std::size_t>(impl.model.n_observables())),
          ptrs_(static_cast<std::size_t>(sens.n_total)),
          row_view_(N_VMake_Serial(static_cast<sunindextype>(n_), row_.data(), ctx)) {
        if (roots_ != nullptr)
            roots_->branches = &branches_;
        if (events_ != nullptr)
            events_->attach_branches(&branches_);
    }

    const std::vector<double> *branches_ptr() const { return &branches_; }

    void flip(const std::vector<HeldFlip> &flips) override {
        restore_nominal();
        set_held_branches(impl_.model, branches_, flips);
        flipped_ = flips;
        has_flipped_ = true;
    }

    double branch(int slot) const override { return held_branch(branches_, slot); }

    void row_branches(const std::vector<HeldFlip> &flips) override {
        set_held_branches(impl_.model, branches_, flips);
    }

    // As run() records a row of a sensitivity run: the interpreted refresh
    // at the row, the assignment rules' species copied back after the first
    // row, and the columns with the outputs' sensitivities, from which the
    // error floor is refreshed. From a copy of the state: the copy-back must
    // not reach the state a restart is handed. The copy is the last row,
    // which the model is left at.
    void row(int i, double t, const double *x, const double *s) override {
        NetworkModel &model = impl_.model;
        std::copy(x, x + n_, row_.begin());
        if (model.uses_rateof())
            model.refresh_rateof_derivs(t, row_.data());
        model.update_observables(row_.data());
        model.evaluate_functions(t);
        for (std::size_t j = 0; j < obs_buf_.size(); ++j)
            obs_buf_[j] = model.observables()[j].total;
        const double *fvals = model.function_value_cache().data();
        if (i > 0) {
            for (const auto &[fi, si] : ar_copyback_)
                row_[static_cast<std::size_t>(si)] = fvals[fi];
            impl_.note_roundoff_row(mem_, i, t);
        }
        result_.record(i, t, row_.data(), obs_buf_.data());
        if (model.n_functions() > 0)
            result_.record_expressions(i, fvals);
        for (int c = 0; c < sens_.n_total; ++c)
            ptrs_[static_cast<std::size_t>(c)] = s + static_cast<std::size_t>(c) * n_;
        if (sens_.n_p > 0)
            result_.record_sensitivities(i, ptrs_.data(), n_, sens_.n_p);
        if (sens_.n_ic > 0)
            result_.record_sensitivities_ic(i, ptrs_.data() + sens_.n_p, n_, sens_.n_ic);
        outputs_.record_observables(i, row_.data(), ptrs_.data());
        outputs_.record_expressions(i, t, row_.data(), ptrs_.data());
        if (i > 0) {
            // Issue #177, as at run()'s rows.
            impl_.refresh_sens_error_floor(mem_, t, row_view_, data_, sens_, n_);
            impl_.note_state(row_.data(), n_);
            impl_.note_time(t, row_.data(), n_);
        }
    }

    void in_band(double t_now, double t, const double *x) override {
        // A view of x: N_VDestroy leaves the data of a vector it did not make.
        NVectorGuard v(
            N_VMake_Serial(static_cast<sunindextype>(n_), const_cast<double *>(x), ctx_));
        refuse_an_output_inside_the_roundoff(impl_.model, t_now, v, t, rtol_, atol_, atol_v_);
    }

    void require_finite(double t, const double *x, const double *f, const double *fs) override {
        bool ok = true;
        for (int i = 0; i < n_; ++i) {
            if (!std::isfinite(f[i]) || !std::isfinite(x[i])) {
                ok = false;
                break;
            }
        }
        if (!ok && roots_ != nullptr && !roots_->roots.empty()) {
            restore_nominal();
            maybe_refuse_d8_branch(impl_.model, roots_, branches_, t, x);
        }
        require_finite_on_branches(impl_.model, has_flipped_ ? &flipped_ : nullptr, t, x, f, fs,
                                   columns_);
    }

    void require_finite_before(double t, const double *x, const double *f,
                               const std::vector<HeldFlip> &flips) override {
        require_finite_on_branches(impl_.model, &flips, t, x, f, nullptr, columns_, true);
    }

    bool one_instant(double a, double b) const override { return one_switch_instant(a, b); }

    // Contract D12 (a): the narrowest class, so that the other columns may
    // run without these (compute_all_sensitivities retries one at a time).
    [[noreturn]] void refuse_columns(double t, const std::vector<int> &at_a_tie,
                                     const std::vector<int> &no_tau) override {
        auto names = [this](const std::vector<int> &which) {
            std::string out;
            for (std::size_t k = 0; k < which.size(); ++k) {
                if (k > 0)
                    out += k + 1 == which.size() ? " and " : ", ";
                out += columns_[static_cast<std::size_t>(which[k])];
            }
            return out;
        };
        std::ostringstream msg;
        msg << std::setprecision(17) << "Forward sensitivity is refused at t = " << t
            << " for the column" << (at_a_tie.size() + no_tau.size() > 1 ? "s" : "") << " of ";
        if (!at_a_tie.empty()) {
            msg << names(at_a_tie)
                << ": switches cross together there, and which crosses first changes the "
                   "result, so the solution has no derivative with respect to "
                << (at_a_tie.size() > 1 ? "them" : "it") << " there";
            if (!no_tau.empty())
                msg << "; and of ";
        }
        if (!no_tau.empty()) {
            msg << names(no_tau) << ": the time a switch crosses there has no derivative "
                << "with respect to " << (no_tau.size() > 1 ? "them" : "it");
        }
        msg << ". The other columns may be run without "
            << (at_a_tie.size() + no_tau.size() > 1 ? "these" : "this one") << ".";
        throw SensitivityRefusedForParameters(msg.str());
    }

    void check_departing_instant_refusals(double t, const double *x,
                                          const HeldInstant &instant) override {
        restore_nominal();
        check_departing_instant_d8(impl_.model, roots_, branches_, t, x, instant);
    }

    // ── Rooted surface hooks (issue #2055 Part 2) ───────────────────────────

    int n_roots() const override {
        return roots_ != nullptr ? static_cast<int>(roots_->roots.size()) : 0;
    }

    double eval_root(int r, double t, const double *x) override {
        restore_nominal();
        return held_eval_root(impl_.model, roots_, r, t, x);
    }

    void eval_roots(double t, const double *x, std::vector<double> &u) override {
        restore_nominal();
        held_eval_roots(impl_.model, roots_, t, x, u);
    }

    void eval_root_grad(int r, double t, const double *x, std::vector<int> &species,
                        std::vector<double> &gx, double &gt) override {
        restore_nominal();
        held_eval_root_grad(impl_.model, roots_, r, t, x, species, gx, gt);
    }

    void eval_root_gp(int r, double t, const double *x, std::vector<double> &gp) override {
        gp.assign(static_cast<std::size_t>(sens_.n_total), 0.0);
        if (roots_ == nullptr || r < 0 || static_cast<std::size_t>(r) >= roots_->plan->roots.size())
            return;
        restore_nominal();
        const HeldRoot &root = roots_->plan->roots[static_cast<std::size_t>(r)];
        const auto &re = roots_->roots[static_cast<std::size_t>(r)];
        if (root.gp_complete) {
            if (root.gp.empty())
                return;
            impl_.model.set_current_time(t);
            impl_.model.update_observables(x);
            impl_.model.evaluate_functions(t, /*with_deferred=*/false);
            if (impl_.model.uses_rateof()) {
                impl_.model.refresh_rateof_derivs(t, x);
                impl_.model.evaluate_functions(t, /*with_deferred=*/false);
            }
            auto &eval = impl_.model.evaluator();
            for (std::size_t k = 0; k < root.gp.size(); ++k) {
                const int col = root.gp[k].column;
                if (col >= 0 && col < sens_.n_p)
                    gp[static_cast<std::size_t>(col)] = eval.evaluate(re.gp_ids[k]);
            }
            return;
        }
        // Central-difference fallback for residuals whose ∂g/∂p could not be
        // differentiated symbolically (e.g. SBML `rateOf(S)`, `tgamma`, or
        // multi-species `amount_valued` compartment volumes).
        auto &params = const_cast<std::vector<Parameter> &>(impl_.model.parameters());
        auto eval_perturbed = [&](int skip_idx) -> double {
            impl_.model.refresh_derived_params(skip_idx);
            refresh_volume_factors();
            impl_.sync_model_at(t, x, n_);
            return held_eval_root(impl_.model, roots_, r, t, x);
        };
        for (int c = 0; c < sens_.n_p; ++c) {
            const int pidx = sens_.param_indices[static_cast<std::size_t>(c)];
            const double p0 = params[static_cast<std::size_t>(pidx)].value;
            double h = 1e-6 * std::fabs(p0);
            if (h == 0.0)
                h = 1e-9;
            params[static_cast<std::size_t>(pidx)].value = p0 + h;
            const double g_hi = eval_perturbed(pidx);
            params[static_cast<std::size_t>(pidx)].value = p0 - h;
            const double g_lo = eval_perturbed(pidx);
            restore_nominal();
            const double d = (g_hi - g_lo) / (2.0 * h);
            gp[static_cast<std::size_t>(c)] = std::isfinite(d) ? d : 0.0;
        }
        impl_.sync_model_at(t, x, n_);
    }

    double root_tol_g(int r, double /*t*/, const double *x, const std::vector<int> &species,
                      const std::vector<double> &gx) const override {
        if (roots_ == nullptr || r < 0 || static_cast<std::size_t>(r) >= roots_->plan->roots.size())
            return 0.0;
        return held_root_tol_g(roots_->plan->roots[static_cast<std::size_t>(r)], rtol_, atol_,
                               atol_v_, x, species, gx);
    }

    void eval_gdot_column_moves(int r, double t, const double *x, const double *s,
                                const std::vector<int> & /*species*/,
                                const std::vector<double> & /*gx*/, double /*gt*/,
                                std::vector<int> &moving_cols) override {
        moving_cols.clear();
        if (roots_ == nullptr || r < 0 || static_cast<std::size_t>(r) >= roots_->plan->roots.size())
            return;
        restore_nominal();
        auto &params = const_cast<std::vector<Parameter> &>(impl_.model.parameters());
        std::vector<double> f_tmp(static_cast<std::size_t>(n_), 0.0);
        std::vector<int> sp_tmp;
        std::vector<double> gx_tmp;
        double gt_tmp = 0.0;
        auto eval_gdot = [&](const double *x_at) -> double {
            impl_.model.compute_derivs(t, x_at, f_tmp.data());
            held_eval_root_grad(impl_.model, roots_, r, t, x_at, sp_tmp, gx_tmp, gt_tmp);
            double gd = gt_tmp;
            for (std::size_t k = 0; k < sp_tmp.size(); ++k)
                gd += gx_tmp[k] * f_tmp[static_cast<std::size_t>(sp_tmp[k])];
            return gd;
        };
        std::vector<double> xp(static_cast<std::size_t>(n_));
        for (int c = 0; c < sens_.n_total; ++c) {
            const double *sc = s + static_cast<std::size_t>(c) * n_;
            double h = 1e-6;
            const bool is_param = (c < sens_.n_p);
            int pidx = -1;
            double p0 = 0.0;
            if (is_param) {
                pidx = sens_.param_indices[static_cast<std::size_t>(c)];
                p0 = params[static_cast<std::size_t>(pidx)].value;
                h = 1e-6 * std::max(1.0, std::fabs(p0));
            } else {
                double max_x = 1.0;
                for (int i = 0; i < n_; ++i) {
                    if (sc[i] != 0.0)
                        max_x = std::max(max_x, std::fabs(x[i]));
                }
                h = 1e-6 * max_x;
            }
            auto probe = [&](double dir) -> double {
                for (int i = 0; i < n_; ++i)
                    xp[static_cast<std::size_t>(i)] = x[i] + dir * h * sc[i];
                if (is_param) {
                    params[static_cast<std::size_t>(pidx)].value = p0 + dir * h;
                    impl_.model.refresh_derived_params(pidx);
                    refresh_volume_factors();
                    impl_.sync_model_at(t, xp.data(), n_);
                }
                return eval_gdot(xp.data());
            };
            const double gd_hi = probe(+1.0);
            const double gd_lo = probe(-1.0);
            restore_nominal();
            impl_.sync_model_at(t, x, n_);
            if (!std::isfinite(gd_hi) || !std::isfinite(gd_lo)) {
                moving_cols.push_back(c);
                continue;
            }
            const double deriv = (gd_hi - gd_lo) / (2.0 * h);
            const double floor_scale = std::max(1.0, std::fabs(gd_hi) + std::fabs(gd_lo)) *
                                       std::sqrt(std::numeric_limits<double>::epsilon());
            if (std::fabs(deriv) > floor_scale)
                moving_cols.push_back(c);
        }
    }

    void check_root_comoving(double t, const std::vector<double> &tau) override {
        impl_.comoving_refuse_without_a_case(sens_, t, tau);
        // Issue #958: with the frames off for the model's events, a column
        // that would have entered one here is refused, as run()'s
        // comoving_enter refuses it at a state crossing.
        if (sens_.comoving.off_for_events)
            impl_.comoving_refuse_without_a_frame(sens_, t, tau, kComovingStateSwitchRelTol);
    }

    double eval_roundn_scale(int r, int slot_idx, double t, const double *x) override {
        restore_nominal();
        return held_eval_roundn_scale(impl_.model, roots_, r, slot_idx, t, x);
    }

    bool update_dependents(double t, const double *x, bool &rhs_changed) override {
        restore_nominal();
        return held_update_dependents(impl_.model, roots_, branches_, t, x, rhs_changed);
    }

    void sync_root_cells(double t, const double *x) override {
        if (roots_ != nullptr) {
            restore_nominal();
            roots_->sync_cells(impl_.model, t, x);
        }
    }

    void check_departing_refusals(double t, const double *x,
                                  const std::vector<RootHit> &hits) override {
        restore_nominal();
        held_check_departing_refusals(impl_.model, roots_, branches_, t, x, hits);
    }

    void check_rest(double t, double t_prev, double t_end, const double *x,
                    bool from_root) override {
        restore_nominal();
        held_check_rest(impl_.model, roots_, branches_, rest_arrived_, rtol_, atol_, atol_v_, t,
                        t_prev, t_end, x, from_root);
    }

    [[noreturn]] void refuse_slide(double t, const std::vector<int> &slots) override {
        held_throw_slide(t, slots);
    }

    [[noreturn]] void refuse_branch_not_unique(double t, const std::vector<int> &slots) override {
        held_throw_branch_not_unique(t, slots);
    }

    // ── Events (issue #2056 Part 2) ─────────────────────────────────────────

    int n_events() const override { return events_ != nullptr ? events_->n_events() : 0; }

    bool init_events_at_start(double t0, const double *x, std::vector<int> &t0_firing) override {
        restore_nominal();
        return events_ != nullptr && events_->init_at_start(t0, x, t0_firing);
    }

    void finish_events_at_start(double t0, const double *x, bool t0_fired) override {
        restore_nominal();
        if (events_ != nullptr)
            events_->finish_at_start(t0, x, t0_fired);
    }

    double next_pending_event_time() const override {
        return events_ != nullptr ? events_->earliest_pending()
                                  : std::numeric_limits<double>::infinity();
    }

    void on_event_advance(double t_prev, double t_now, const double *x, bool at_output) override {
        if (events_ != nullptr) {
            restore_nominal();
            events_->on_advance(t_prev, t_now, x, at_output);
        }
    }

    bool fire_events(double t, double *x, const std::vector<HeldEventStop> &scheduled_stops,
                     const std::vector<RootHit> &root_hits, const std::vector<int> &seed_risers,
                     double root_tol, bool on_crossing,
                     const std::function<void(int)> &on_after_fire, std::vector<int> &fired_events,
                     std::vector<held::HeldEventFireInfo> *fire_records = nullptr) override {
        restore_nominal();
        return events_ != nullptr &&
               events_->fire_events(t, x, scheduled_stops, root_hits, seed_risers, root_tol,
                                    on_crossing, on_after_fire, fired_events, fire_records);
    }

    std::vector<char> read_triggers(double t, const double *x) override {
        restore_nominal();
        return events_ != nullptr ? events_->read_triggers(t, x) : std::vector<char>{};
    }

    void hold_triggers(std::vector<signed char> sides) override {
        if (events_ != nullptr)
            events_->hold_triggers(std::move(sides));
    }

    bool event_moves_schedule(int ei) const override {
        return events_ != nullptr && events_->moves_schedule(ei);
    }

    HeldRescheduleResult reschedule(double t_now, double t_end, const double *x, const double *s,
                                    const std::vector<int> &fired_events,
                                    bool with_future) override {
        if (!plan_.reschedule_fn)
            return {};
        const std::vector<double> state_vec(x, x + n_);
        std::vector<double> sens_vec;
        if (with_future && s != nullptr && sens_.n_total > 0)
            sens_vec.assign(s, s + static_cast<std::size_t>(n_) *
                                       static_cast<std::size_t>(sens_.n_total));
        return plan_.reschedule_fn(t_now, t_end, state_vec, sens_vec, fired_events, with_future);
    }

    void sync_event_roots() override {
        if (events_ != nullptr)
            events_->sync_event_roots();
    }

    void note_event_on_surface(double t, const double *x, int fired_ei) override {
        if (roots_ == nullptr || roots_->plan->roots.empty())
            return;
        restore_nominal();
        const auto &events = impl_.model.events();
        if (fired_ei < 0 || static_cast<std::size_t>(fired_ei) >= events.size())
            return;
        const auto &assigns = events[static_cast<std::size_t>(fired_ei)].assignments;
        if (assigns.empty())
            return;
        const std::size_t nr = roots_->plan->roots.size();
        if (rest_arrived_.size() != nr)
            rest_arrived_.assign(nr, 0);
        for (std::size_t r = 0; r < nr; ++r) {
            if (rest_arrived_[r] == 0)
                continue;
            const HeldRoot &root = roots_->plan->roots[r];
            bool touches = false;
            for (const HeldPartial &gp : root.gx) {
                for (const auto &asg : assigns) {
                    if (asg.first == gp.species) {
                        touches = true;
                        break;
                    }
                }
                if (touches)
                    break;
            }
            if (!touches)
                continue;
            if (held_eval_root(impl_.model, roots_, static_cast<int>(r), t, x) == 0.0)
                rest_arrived_[r] = 0;
        }
    }

    // Which of the plan's located events this one is, or -1.
    int event_root_of(int event_idx) const {
        const auto &all = roots_->event_roots;
        const auto at = std::find_if(all.begin(), all.end(),
                                     [&](const auto &root) { return root.event_idx == event_idx; });
        return at == all.end() ? -1 : static_cast<int>(at - all.begin());
    }

    held::HeldEventRootTau eval_event_root_tau(int event_idx, double t, double t_span,
                                               const double *x, const double *s,
                                               const std::vector<double> &f_before,
                                               const std::vector<double> &f_scale,
                                               const std::vector<std::size_t> &f_terms) override {
        held::HeldEventRootTau out;
        const int nc = sens_.n_total;
        out.tau.assign(static_cast<std::size_t>(nc), 0.0);
        if (roots_ == nullptr || nc <= 0)
            return out;
        const int eri = event_root_of(event_idx);
        if (eri < 0)
            return out;
        restore_nominal();
        const auto &her = plan_.event_roots[static_cast<std::size_t>(eri)];
        const auto &er = roots_->event_roots[static_cast<std::size_t>(eri)];
        out.reads_state = her.reads_state;
        if (!er.has_residual || er.residual_id < 0) {
            const std::vector<double> xm(x, x + n_);
            std::vector<std::vector<double>> sm(static_cast<std::size_t>(nc),
                                                std::vector<double>(static_cast<std::size_t>(n_)));
            for (int c = 0; c < nc; ++c)
                std::copy(s + static_cast<std::size_t>(c) * n_,
                          s + static_cast<std::size_t>(c + 1) * n_,
                          sm[static_cast<std::size_t>(c)].begin());
            std::vector<double> cand;
            if (impl_.state_trigger_dtstar(event_idx, t, n_, xm, f_before, sm, sens_, cand) &&
                cand.size() == static_cast<std::size_t>(nc)) {
                out.tau = std::move(cand);
            }
            return out;
        }
        auto &model = impl_.model;
        auto &eval = model.evaluator();
        impl_.sync_model_at(t, x, n_);
        const double residual = eval.evaluate(er.residual_id);

        std::vector<int> sp;
        std::vector<double> gx;
        double gt = 0.0;
        if (her.grad_complete) {
            sp.reserve(her.gx.size());
            gx.reserve(her.gx.size());
            for (std::size_t k = 0; k < her.gx.size(); ++k) {
                sp.push_back(her.gx[k].species);
                gx.push_back(eval.evaluate(er.gx_ids[k]));
            }
            gt = er.gt_id >= 0 ? eval.evaluate(er.gt_id) : 0.0;
        } else {
            std::vector<double> xw(x, x + n_);
            for (int j = 0; j < n_; ++j) {
                const double xj = x[j];
                double h = 1e-6 * std::fabs(xj);
                if (h == 0.0)
                    h = 1e-9;
                xw[static_cast<std::size_t>(j)] = xj + h;
                impl_.sync_model_at(t, xw.data(), n_);
                const double gp_v = eval.evaluate(er.residual_id);
                xw[static_cast<std::size_t>(j)] = xj - h;
                impl_.sync_model_at(t, xw.data(), n_);
                const double gm_v = eval.evaluate(er.residual_id);
                xw[static_cast<std::size_t>(j)] = xj;
                const double d = (gp_v - gm_v) / (2.0 * h);
                if (std::isfinite(d) && d != 0.0) {
                    sp.push_back(j);
                    gx.push_back(d);
                }
            }
            const double ht = std::max(1e-6 * std::fabs(t), 1e-12);
            impl_.sync_model_at(t + ht, x, n_);
            const double gt_hi = eval.evaluate(er.residual_id);
            impl_.sync_model_at(t - ht, x, n_);
            const double gt_lo = eval.evaluate(er.residual_id);
            gt = (gt_hi - gt_lo) / (2.0 * ht);
            if (!std::isfinite(gt))
                gt = 0.0;
            impl_.sync_model_at(t, x, n_);
        }

        std::vector<double> gp(static_cast<std::size_t>(nc), 0.0);
        if (her.gp_complete) {
            for (std::size_t k = 0; k < her.gp.size(); ++k) {
                const int col = her.gp[k].column;
                if (col >= 0 && col < sens_.n_p)
                    gp[static_cast<std::size_t>(col)] = eval.evaluate(er.gp_ids[k]);
            }
        } else {
            auto &params = const_cast<std::vector<Parameter> &>(model.parameters());
            for (int c = 0; c < sens_.n_p; ++c) {
                const int pidx = sens_.param_indices[static_cast<std::size_t>(c)];
                const double p0 = params[static_cast<std::size_t>(pidx)].value;
                double h = 1e-6 * std::fabs(p0);
                if (h == 0.0)
                    h = 1e-9;
                params[static_cast<std::size_t>(pidx)].value = p0 + h;
                model.refresh_derived_params(pidx);
                refresh_volume_factors();
                impl_.sync_model_at(t, x, n_);
                const double g_hi = eval.evaluate(er.residual_id);
                params[static_cast<std::size_t>(pidx)].value = p0 - h;
                model.refresh_derived_params(pidx);
                refresh_volume_factors();
                impl_.sync_model_at(t, x, n_);
                const double g_lo = eval.evaluate(er.residual_id);
                restore_nominal();
                const double d = (g_hi - g_lo) / (2.0 * h);
                gp[static_cast<std::size_t>(c)] = std::isfinite(d) ? d : 0.0;
            }
            impl_.sync_model_at(t, x, n_);
        }

        const std::size_t m = sp.size();
        std::vector<double> fv(m), fs(m);
        std::vector<std::size_t> ft(m);
        for (std::size_t k = 0; k < m; ++k) {
            const auto sk = static_cast<std::size_t>(sp[k]);
            fv[k] = f_before[sk];
            fs[k] = f_scale[sk];
            ft[k] = f_terms[sk];
        }
        const crossing::Sum gdot =
            crossing::dot_plus_scaled(gx.data(), fv.data(), fs.data(), ft.data(), m, gt);

        double sum_sq = 0.0;
        for (std::size_t k = 0; k < m; ++k) {
            const int j = sp[k];
            const double atj = atol_v_.empty() ? atol_ : atol_v_[static_cast<std::size_t>(j)];
            const double unit = rtol_ * std::fabs(x[j]) + atj;
            const double c = std::fabs(gx[k]) * unit;
            sum_sq += c * c;
        }
        const double tol_g = std::sqrt(sum_sq);

        out.grazing = crossing::zero_to_within_rounding(gdot) ||
                      (her.reads_state && tol_g > 0.0 &&
                       std::fabs(gdot.value) * std::max(t_span, 1.0) <= tol_g);
        if (!out.grazing && std::fabs(gdot.value) > 0.0)
            out.sigma_t = tol_g / std::fabs(gdot.value);
        if (!out.grazing)
            out.away = std::fabs(residual) / std::fabs(gdot.value);

        for (int j = 0; j < nc; ++j) {
            const double *sj = s + static_cast<std::size_t>(j) * n_;
            crossing::Sum num;
            for (std::size_t k = 0; k < m; ++k) {
                const double term = gx[k] * sj[sp[k]];
                if (term != 0.0) {
                    num.value += term;
                    num.scale += std::fabs(term);
                    ++num.terms;
                }
            }
            const double gpj = gp[static_cast<std::size_t>(j)];
            if (gpj != 0.0) {
                num.value += gpj;
                num.scale += std::fabs(gpj);
                ++num.terms;
            }
            if (out.grazing) {
                out.tau[static_cast<std::size_t>(j)] =
                    (num.terms > 0 && !crossing::zero_to_within_rounding(num))
                        ? std::numeric_limits<double>::quiet_NaN()
                        : 0.0;
            } else {
                out.tau[static_cast<std::size_t>(j)] = -num.value / gdot.value;
            }
        }
        return out;
    }

    double event_jump_rel_tol() const override { return kEventJumpRelTol; }

    void build_event_fire_jacobian(double t_evt, const held::HeldEventFireInfo &info,
                                   const std::vector<double> & /*x_before*/,
                                   const std::vector<char> &assigned_before,
                                   const std::vector<char> &species_moves, bool any_tau_moves,
                                   crossing::Fire &out) override {
        out = {};
        out.reads_trigger_time = info.from_trigger_time;
        // Where the fire's values were read at its trigger, the sensitivities
        // they read are those the last fire before that read left.
        out.armed_by = info.from_trigger_time ? info.read_after : info.armed_by;
        out.priority = info.priority;
        auto &model = impl_.model;
        const auto &events = model.events();
        if (info.event_idx < 0 || static_cast<std::size_t>(info.event_idx) >= events.size())
            return;
        const Event &ev = events[static_cast<std::size_t>(info.event_idx)];
        const int nc = sens_.n_total;
        auto &eval = model.evaluator();
        auto &params = const_cast<std::vector<Parameter> &>(model.parameters());
        auto &sp_vec = const_cast<std::vector<Species> &>(model.species());

        restore_nominal();
        const std::vector<double> saved_branches = branches_;
        if (!info.b_at_read.empty() && info.b_at_read.size() == branches_.size())
            model.set_branch_values(info.b_at_read);

        std::vector<double> xread = info.x_at_read;
        std::vector<double> xwork = xread;
        auto sync_state = [&](double t_eval) {
            for (int i = 0; i < n_; ++i)
                sp_vec[static_cast<std::size_t>(i)].concentration =
                    xwork[static_cast<std::size_t>(i)];
            model.update_observables(xwork.data());
            model.evaluate_functions(t_eval);
            if (model.uses_rateof()) {
                model.refresh_rateof_derivs(t_eval, xwork.data());
                model.evaluate_functions(t_eval);
            }
        };
        auto perturbed_sync = [&](int skip_idx) {
            sync_state(t_evt);
            model.refresh_derived_params(skip_idx);
            refresh_volume_factors();
            sync_state(t_evt);
        };
        auto widen_diff = [&](const std::function<double(double)> &value_at, double h,
                              double value_here, double value_size, double &d, double &rounding) {
            if (!std::isfinite(d) || !(rounding > kAssignedDerivativeRelTol * std::fabs(d)))
                return;
            const double eps = std::numeric_limits<double>::epsilon();
            const double narrow = d;
            const double narrow_rounding = rounding;
            std::vector<double> steps;
            for (double wide = 1e-6 * value_size; wide > 4.0 * h; wide *= 1e-2)
                steps.push_back(wide);
            double last = d;
            double last_rounding = rounding;
            double last_width = h;
            double width = h;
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
            if (width > h && d != 0.0) {
                const double probe = 16.0 * eps * value_size / std::fabs(d);
                if (probe < 0.25 * width) {
                    const double p_hi = value_at(probe);
                    const double p_lo = value_at(-probe);
                    const double d_probe = (p_hi - p_lo) / (2.0 * probe);
                    const double p_round = 4.0 * eps * value_size / probe;
                    if (!std::isfinite(d_probe) ||
                        std::fabs(d_probe - d) > p_round + 0.5 * std::fabs(d)) {
                        d = narrow;
                        rounding = narrow_rounding;
                    }
                }
            }
        };
        auto smooth_across = [&](const std::function<double(double)> &value_at, double h, double lo,
                                 double here, double hi, double reach, double moved) -> bool {
            const double span = std::fabs(hi - here) + std::fabs(here - lo);
            if (!std::isfinite(span))
                return false;
            if (span == 0.0) {
                const double off = 0.6180339887498949 * h;
                const double may =
                    std::max(std::min(16.0 * std::numeric_limits<double>::epsilon() * reach,
                                      2.0 * kAssignedDifferenceStep * kAssignedSmoothRelTol *
                                          std::fabs(here)),
                             std::numeric_limits<double>::min());
                return std::fabs(value_at(off) - here) <= may &&
                       std::fabs(value_at(-off) - here) <= may;
            }
            const double half_hi = value_at(0.5 * h);
            const double half_lo = value_at(-0.5 * h);
            const double whole = (hi - here) - (here - lo);
            const double half = (half_hi - here) - (here - half_lo);
            const double size = std::max({std::fabs(lo), std::fabs(here), std::fabs(hi)});
            const double rounding =
                std::min(16.0 * std::numeric_limits<double>::epsilon() * reach,
                         2.0 * kAssignedDifferenceStep * kAssignedSmoothRelTol * size);
            const double allowed = std::max(
                {kAssignedSmoothRelTol * span, rounding, std::numeric_limits<double>::min()});
            if (std::fabs((hi - lo) - 2.0 * (half_hi - half_lo)) <= allowed &&
                std::fabs(half - 0.25 * whole) <= allowed)
                return true;
            const double up = hi - here;
            const double down = lo - here;
            const double half_up = half_hi - here;
            const double half_down = half_lo - here;
            auto as_a_power = [](double ws, double hs) {
                if (ws == 0.0)
                    return hs == 0.0;
                const double ratio = hs / ws;
                return ratio > 1.0 / 4096.0 && ratio <= 0.3;
            };
            const double even = std::max(rounding, std::numeric_limits<double>::min());
            if (up != 0.0 && std::fabs(up - down) <= even &&
                std::fabs(half_up - half_down) <= even && as_a_power(up, half_up))
                return true;
            const double moves = std::max(std::fabs(up), std::fabs(down));
            const double scale = std::fabs(here) <= moves ? 1.0 : std::min(std::fabs(here), 1.0);
            const double cap = kAssignedFlatSlope * scale * h / std::max(moved, 1.0);
            return as_a_power(up, half_up) && as_a_power(down, half_down) && moves <= cap;
        };

        sync_state(t_evt);

        std::vector<std::size_t> assign_order;
        std::vector<int> row_pos(static_cast<std::size_t>(n_), -1);
        for (std::size_t a = 0; a < ev.assignments.size(); ++a) {
            const int k = ev.assignments[a].first;
            if (k < 0 || k >= n_)
                continue;
            if (row_pos[static_cast<std::size_t>(k)] >= 0) {
                assign_order[static_cast<std::size_t>(row_pos[static_cast<std::size_t>(k)])] = a;
            } else {
                row_pos[static_cast<std::size_t>(k)] = static_cast<int>(assign_order.size());
                assign_order.push_back(a);
            }
        }
        const std::size_t m = assign_order.size();
        out.rows.reserve(m);
        out.h_x.assign(m * static_cast<std::size_t>(n_), 0.0);
        out.h_p.assign(m * static_cast<std::size_t>(nc), 0.0);
        out.h_t.assign(m, 0.0);

        auto restore_all = [&]() {
            restore_nominal();
            if (!saved_branches.empty())
                model.set_branch_values(saved_branches);
            impl_.sync_model_at(t_evt, xread.data(), n_);
        };

        for (std::size_t r = 0; r < m; ++r) {
            const std::size_t a = assign_order[r];
            const int k = ev.assignments[a].first;
            const int vexpr = ev.assignments[a].second;
            out.rows.push_back(static_cast<std::size_t>(k));

            if (is_resize_rescale(ev, a) && a < info.values.size()) {
                bool moved = false;
                if (info.from_trigger_time) {
                    std::vector<int> sup;
                    const bool own = ev.assignment_rescale_base[a] >= 0;
                    model.expression_support(own ? ev.assignment_rescale_size_expr[a] : vexpr, &sup,
                                             nullptr);
                    for (int j : sup)
                        if (j >= 0 && j < n_ &&
                            static_cast<std::size_t>(j) < assigned_before.size() &&
                            assigned_before[static_cast<std::size_t>(j)] != 0 && (own || j != k))
                            moved = true;
                }
                const double v_expr = eval.evaluate(vexpr);
                const double v = info.values[a];
                if (moved || !(std::fabs(v_expr - v) <=
                               1e-9 * std::max({1.0, std::fabs(v), std::fabs(v_expr)}))) {
                    restore_all();
                    const std::string id = ev.id.empty() ? std::to_string(info.event_idx) : ev.id;
                    throw SensitivityUnsupported(
                        "Forward sensitivity (held engine): event '" + id +
                        "' resizes a compartment after an earlier same-instant held event "
                        "changed the compartment's size or what its new size reads, and the "
                        "derivative of that composition is not implemented. The trajectory itself "
                        "is unaffected; run without sensitivities, or give the events different "
                        "times.");
                }
            }

            std::vector<int> x_support, p_support;
            model.expression_support(vexpr, &x_support, &p_support);
            const std::unordered_set<int> p_support_set(p_support.begin(), p_support.end());
            auto refuse_not_smooth = [&](const std::string &in) {
                restore_all();
                throw SensitivityRefusedForParameters(
                    "Forward sensitivity: the value event '" + ev.id + "' assigns to '" +
                    model.species()[static_cast<std::size_t>(k)].name +
                    "' at t=" + std::to_string(t_evt) + " is not smooth in " + in +
                    " where it is read: it steps, bends or turns within a part in a million of "
                    "that point, is not finite there, or rounds by more than a part in 1e3 of "
                    "what it moves by there, so the derivative the sensitivity needs is not "
                    "defined, or is not what a difference across it gives. Move the step away "
                    "from the event, or drop the parameters that reach it from "
                    "sensitivity_params.");
            };

            const double value_here = eval.evaluate(vexpr);
            double reach = std::fabs(value_here);
            for (int j : x_support)
                reach = std::max(reach, std::fabs(xread[static_cast<std::size_t>(j)]));
            for (int pi : p_support)
                reach = std::max(reach, std::fabs(params[static_cast<std::size_t>(pi)].value));

            for (int j : x_support) {
                if (j < 0 || j >= n_)
                    continue;
                const bool j_moves = static_cast<std::size_t>(j) >= species_moves.size() ||
                                     species_moves[static_cast<std::size_t>(j)] != 0;
                const double xj = xread[static_cast<std::size_t>(j)];
                double h = kAssignedDifferenceStep * std::fabs(xj);
                if (h == 0.0)
                    h = 1e-9;
                xwork[static_cast<std::size_t>(j)] = xj + h;
                sync_state(t_evt);
                const double f_hi = eval.evaluate(vexpr);
                xwork[static_cast<std::size_t>(j)] = xj - h;
                sync_state(t_evt);
                const double f_lo = eval.evaluate(vexpr);
                double d = (f_hi - f_lo) / (2.0 * h);
                const double vsize = std::max(std::fabs(f_hi), std::fabs(f_lo));
                double rounding = 2.0 * std::numeric_limits<double>::epsilon() * vsize / h;
                const std::function<double(double)> value_at = [&](double offset) {
                    xwork[static_cast<std::size_t>(j)] = xj + offset;
                    sync_state(t_evt);
                    return eval.evaluate(vexpr);
                };
                if (j_moves) {
                    const bool smooth =
                        smooth_across(value_at, h, f_lo, value_here, f_hi, reach, std::fabs(xj));
                    if (!smooth) {
                        xwork[static_cast<std::size_t>(j)] = xj;
                        refuse_not_smooth("the species '" +
                                          model.species()[static_cast<std::size_t>(j)].name + "'");
                    }
                }
                widen_diff(value_at, h, value_here, vsize, d, rounding);
                xwork[static_cast<std::size_t>(j)] = xj;
                out.h_x[r * static_cast<std::size_t>(n_) + static_cast<std::size_t>(j)] =
                    std::isfinite(d) ? d : 0.0;
            }
            sync_state(t_evt);

            for (int col = 0; col < sens_.n_p; ++col) {
                const int pidx = sens_.param_indices[static_cast<std::size_t>(col)];
                if (p_support_set.count(pidx) == 0)
                    continue;
                const double p0 = params[static_cast<std::size_t>(pidx)].value;
                double h = kAssignedDifferenceStep * std::fabs(p0);
                if (h == 0.0)
                    h = 1e-9;
                params[static_cast<std::size_t>(pidx)].value = p0 + h;
                perturbed_sync(pidx);
                const double f_hi = eval.evaluate(vexpr);
                params[static_cast<std::size_t>(pidx)].value = p0 - h;
                perturbed_sync(pidx);
                const double f_lo = eval.evaluate(vexpr);
                double d = (f_hi - f_lo) / (2.0 * h);
                const double vsize = std::max(std::fabs(f_hi), std::fabs(f_lo));
                double rounding = 2.0 * std::numeric_limits<double>::epsilon() * vsize / h;
                const std::function<double(double)> value_at = [&](double offset) {
                    params[static_cast<std::size_t>(pidx)].value = p0 + offset;
                    perturbed_sync(pidx);
                    return eval.evaluate(vexpr);
                };
                const bool smooth =
                    smooth_across(value_at, h, f_lo, value_here, f_hi, reach, std::fabs(p0));
                widen_diff(value_at, h, value_here, vsize, d, rounding);
                params[static_cast<std::size_t>(pidx)].value = p0;
                perturbed_sync(pidx);
                if (!smooth)
                    refuse_not_smooth("the parameter '" +
                                      params[static_cast<std::size_t>(pidx)].name + "'");
                out.h_p[r * static_cast<std::size_t>(nc) + static_cast<std::size_t>(col)] =
                    std::isfinite(d) ? d : 0.0;
            }
            sync_state(t_evt);

            if (any_tau_moves) {
                const double ht = std::max(kAssignedDifferenceStep * std::fabs(t_evt), 1e-12);
                const std::function<double(double)> at_offset = [&](double offset) {
                    sync_state(t_evt + offset);
                    return eval.evaluate(vexpr);
                };
                const double c_hi = at_offset(ht);
                const double c_lo = at_offset(-ht);
                const double dcdt = (c_hi - c_lo) / (2.0 * ht);
                const bool smooth =
                    smooth_across(at_offset, ht, c_lo, value_here, c_hi, reach, std::fabs(t_evt));
                sync_state(t_evt);
                if (!smooth)
                    refuse_not_smooth("the time");
                out.h_t[r] = std::isfinite(dcdt) ? dcdt : 0.0;
            }
        }
        restore_all();
    }

    void eval_events_map(double t, const std::vector<double> &x_in,
                         const std::vector<int> &event_indices,
                         std::vector<double> &x_out) override {
        x_out = x_in;
        if (event_indices.empty())
            return;
        restore_nominal();
        auto &model = impl_.model;
        const auto &events = model.events();
        auto &eval = model.evaluator();
        for (int ei : event_indices) {
            if (ei < 0 || static_cast<std::size_t>(ei) >= events.size())
                continue;
            impl_.sync_model_at(t, x_out.data(), n_);
            const Event &ev = events[static_cast<std::size_t>(ei)];
            std::vector<double> nv(ev.assignments.size());
            for (std::size_t a = 0; a < ev.assignments.size(); ++a)
                nv[a] = eval.evaluate(ev.assignments[a].second);
            for (std::size_t a = 0; a < ev.assignments.size(); ++a) {
                const int sp = ev.assignments[a].first;
                if (sp >= 0 && sp < n_)
                    x_out[static_cast<std::size_t>(sp)] = nv[a];
            }
        }
        impl_.sync_model_at(t, x_in.data(), n_);
    }

    void eval_event_apply(double t, const std::vector<double> &x_read, int event_idx,
                          std::vector<double> &x_target) override {
        auto &model = impl_.model;
        const auto &events = model.events();
        if (event_idx < 0 || static_cast<std::size_t>(event_idx) >= events.size())
            return;
        restore_nominal();
        impl_.sync_model_at(t, x_read.data(), n_);
        const Event &ev = events[static_cast<std::size_t>(event_idx)];
        auto &eval = model.evaluator();
        std::vector<double> nv(ev.assignments.size());
        for (std::size_t a = 0; a < ev.assignments.size(); ++a)
            nv[a] = eval.evaluate(ev.assignments[a].second);
        for (std::size_t a = 0; a < ev.assignments.size(); ++a) {
            const int sp = ev.assignments[a].first;
            if (sp >= 0 && sp < n_)
                x_target[static_cast<std::size_t>(sp)] = nv[a];
        }
    }

    void eval_event_triggers(double t, const std::vector<double> &x,
                             std::vector<char> &truths) override {
        auto &model = impl_.model;
        const auto &events = model.events();
        truths.assign(events.size(), 0);
        if (events.empty())
            return;
        restore_nominal();
        impl_.sync_model_at(t, x.data(), n_);
        auto &eval = model.evaluator();
        for (std::size_t ei = 0; ei < events.size(); ++ei) {
            if (events[ei].trigger_expr_idx >= 0)
                truths[ei] = (eval.evaluate(events[ei].trigger_expr_idx) > 0.5) ? 1 : 0;
        }
    }

    double eval_event_priority(double t, const std::vector<double> &x, int event_idx) override {
        auto &model = impl_.model;
        const auto &events = model.events();
        if (event_idx < 0 || static_cast<std::size_t>(event_idx) >= events.size())
            return 0.0;
        const Event &ev = events[static_cast<std::size_t>(event_idx)];
        if (ev.priority_expr_idx < 0)
            return static_cast<double>(ev.priority);
        restore_nominal();
        impl_.sync_model_at(t, x.data(), n_);
        return model.evaluator().evaluate(ev.priority_expr_idx);
    }

    bool eval_event_orders_commute(double t, const std::vector<double> &x_before,
                                   const std::vector<int> &order_a,
                                   const std::vector<int> &order_b) override {
        std::vector<double> xa, xb;
        eval_events_map(t, x_before, order_a, xa);
        eval_events_map(t, x_before, order_b, xb);
        for (int i = 0; i < n_; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            if (!std::isfinite(xa[ui]) || !std::isfinite(xb[ui]))
                return false;
            crossing::Sum diff;
            diff.value = xa[ui] - xb[ui];
            diff.scale = std::fabs(xa[ui]) + std::fabs(xb[ui]);
            diff.terms = (xa[ui] != 0.0 ? 1 : 0) + (xb[ui] != 0.0 ? 1 : 0);
            if (!crossing::zero_to_within_rounding(diff))
                return false;
        }
        return true;
    }

    void tick() override {
        if (budget_.active())
            budget_.check();
    }

    const double *last_row() const { return row_.data(); }

  private:
    // Updates Species::volume_factor from the current parameter values without
    // touching initial_conc / concentration (used during FD perturbations of
    // compartment volume parameters and on nominal restoration).
    void refresh_volume_factors() {
        const auto &params = impl_.model.parameters();
        auto &sps = const_cast<std::vector<Species> &>(impl_.model.species());
        for (auto &sp : sps) {
            if (sp.volume_param_idx0 >= 0 &&
                static_cast<std::size_t>(sp.volume_param_idx0) < params.size()) {
                sp.volume_factor = params[static_cast<std::size_t>(sp.volume_param_idx0)].value;
            }
        }
    }

    // Restores nominal sensitivity parameters while preserving the currently
    // held branch slots (which may have been flipped before parameters_changed
    // propagates them back into sens_.p_nominal).
    void restore_nominal() {
        impl_.restore_nominal_params(sens_);
        refresh_volume_factors();
        if (!branches_.empty())
            impl_.model.set_branch_values(branches_);
    }
    Impl &impl_;
    void *mem_;
    SUNContext ctx_;
    CvodeUserData &data_;
    SensitivityState &sens_;
    Result &result_;
    OutputSensitivities &outputs_;
    std::vector<std::pair<int, int>> ar_copyback_;
    const HeldPlan &plan_;
    std::vector<double> branches_;
    double rtol_;
    double atol_;
    const std::vector<double> &atol_v_;
    WallClockBudget &budget_;
    std::vector<std::string> columns_;
    HeldRootRuntime *roots_ = nullptr;
    HeldEventRuntime *events_ = nullptr;
    int n_;
    std::vector<double> row_;
    std::vector<double> obs_buf_;
    std::vector<const double *> ptrs_;
    NVectorGuard row_view_;
    std::vector<char> rest_arrived_;
    std::vector<HeldFlip> flipped_;
    bool has_flipped_ = false;
};

} // namespace bngsim
