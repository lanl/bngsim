// The model behind held::run's questions, and how a held run's rows are recorded.

#include "held_host.hpp"

#include "held_slides.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace bngsim {

// ─── The output rows ────────────────────────────────────────────────────────

void CvodeSimulator::Impl::HeldPlainRows::record(int i, double t, const double * /*s*/) {
    const auto outputs = [&] { return rows_.outputs(t, row_.data()); };
    HeldSlides *slides = w_.user_data.held_slides;
    const double *fvals =
        slides != nullptr && slides->any()
            ? slides->outputs(t, row_.data(), static_cast<std::size_t>(impl_.model.n_functions()),
                              outputs)
            : outputs();
    if (i > 0)
        impl_.note_roundoff_row(w_.cvode_mem, i, t);
    rows_.record(i, t, row_.data(), fvals, i > 0);
}

CvodeSimulator::Impl::HeldColumnRows::HeldColumnRows(Impl &impl, const HeldSolver &solver,
                                                     SensitivityState &sens, Result &result,
                                                     OutputSensitivities &outputs)
    : HeldRows(impl.model.n_species()), impl_(impl), solver_(solver), sens_(sens), result_(result),
      outputs_(outputs), ar_copyback_(build_assignment_rule_copyback(impl.model)),
      observables_(static_cast<std::size_t>(impl.model.n_observables())),
      column_ptrs_(static_cast<std::size_t>(sens.n_total)),
      row_view_(N_VMake_Serial(static_cast<sunindextype>(row_.size()), row_.data(), solver.ctx)) {}

// The interpreted refresh at the row, the assignment rules' species copied back after the
// first row, and the columns with the outputs' sensitivities, from which the error floor is
// refreshed.
void CvodeSimulator::Impl::HeldColumnRows::record(int i, double t, const double *s) {
    NetworkModel &model = impl_.model;
    const int n = static_cast<int>(row_.size());
    if (model.uses_rateof())
        model.refresh_rateof_derivs(t, row_.data());
    model.update_observables(row_.data());
    model.evaluate_functions(t);
    for (std::size_t j = 0; j < observables_.size(); ++j)
        observables_[j] = model.observables()[j].total;
    const double *fvals = model.function_value_cache().data();
    if (i > 0) {
        for (const auto &[fi, si] : ar_copyback_)
            row_[static_cast<std::size_t>(si)] = fvals[fi];
        impl_.note_roundoff_row(solver_.mem, i, t);
    }
    result_.record(i, t, row_.data(), observables_.data());
    if (model.n_functions() > 0)
        result_.record_expressions(i, fvals);
    for (int c = 0; c < sens_.n_total; ++c)
        column_ptrs_[static_cast<std::size_t>(c)] = s + static_cast<std::size_t>(c) * n;
    if (sens_.n_p > 0)
        result_.record_sensitivities(i, column_ptrs_.data(), n, sens_.n_p);
    if (sens_.n_ic > 0)
        result_.record_sensitivities_ic(i, column_ptrs_.data() + sens_.n_p, n, sens_.n_ic);
    outputs_.record_observables(i, row_.data(), column_ptrs_.data());
    outputs_.record_expressions(i, t, row_.data(), column_ptrs_.data());
    if (i > 0) {
        // Issue #177, as at run()'s rows.
        impl_.refresh_sens_error_floor(solver_.mem, t, row_view_, solver_.data, sens_, n);
        impl_.note_state(row_.data(), n);
        impl_.note_time(t, row_.data(), n);
    }
}

// ─── The run ────────────────────────────────────────────────────────────────

void CvodeSimulator::Impl::HeldHost::flip(const std::vector<HeldFlip> &flips) {
    restore_nominal();
    set_held_branches(model_, branches_, flips);
    flipped_ = flips;
    has_flipped_ = true;
}

void CvodeSimulator::Impl::HeldHost::in_band(double t_now, double t, const double *x) {
    // A view of x: N_VDestroy leaves the data of a vector it did not make.
    NVectorGuard v(
        N_VMake_Serial(static_cast<sunindextype>(n_), const_cast<double *>(x), solver_.ctx));
    refuse_an_output_inside_the_roundoff(model_, t_now, v, t, solver_.rtol, solver_.atol,
                                         solver_.atol_v);
}

void CvodeSimulator::Impl::HeldHost::require_finite(double t, const double *x, const double *f,
                                                    const double *fs) {
    // Contract D8's refusals first, so that the switch at fault is the one named (PR #2302).
    const auto finite = [](double v) { return std::isfinite(v); };
    const bool ok = std::all_of(f, f + n_, finite) && std::all_of(x, x + n_, finite);
    if (!ok && n_roots() > 0) {
        restore_nominal();
        maybe_refuse_d8_branch(model_, roots_, branches_, t, x);
    }
    require_finite_on_branches(model_, has_flipped_ ? &flipped_ : nullptr, t, x, f, fs,
                               column_names());
}

void CvodeSimulator::Impl::HeldHost::require_finite_before(double t, const double *x,
                                                           const double *f,
                                                           const std::vector<HeldFlip> &flips) {
    require_finite_on_branches(model_, &flips, t, x, f, nullptr, column_names(),
                               /*leaving=*/true);
}

// ─── Rooted surfaces ────────────────────────────────────────────────────────

void CvodeSimulator::Impl::HeldHost::sync_root_cells(double t, const double *x) {
    if (roots_ == nullptr)
        return;
    restore_nominal();
    roots_->sync_cells(model_, t, x);
}

double CvodeSimulator::Impl::HeldHost::root_tolerance(int r, const double *x,
                                                      const std::vector<int> &species,
                                                      const std::vector<double> &gx) {
    return held_root_tol_g(roots_->plan->roots[static_cast<std::size_t>(r)], solver_.tolerances(),
                           x, species, gx);
}

void CvodeSimulator::Impl::HeldHost::check_rest(double t, double t_prev, double t_end,
                                                const double *x, bool from_root,
                                                const std::vector<RootHit> &hits) {
    if (takes_rest_)
        return;
    restore_nominal();
    held_check_rest(solver_, roots_, branches_, rest_arrived_, t, t_prev, t_end, x, from_root,
                    hits);
}

bool CvodeSimulator::Impl::HeldHost::same_surface(double t, const double *x, int r, int other,
                                                  int &way) {
    return held_same_surface(model_, *roots_, t, x, r, other, way);
}

held::Slides *CvodeSimulator::Impl::HeldHost::slides() {
    return roots_ != nullptr ? roots_->slides : nullptr;
}

void CvodeSimulator::Impl::HeldHost::refuse_slide(double t, const std::vector<int> &slots) {
    if (columns_ != nullptr)
        held_refuse_columns_on_a_slide(t, slots);
    held_throw_slide(t, slots);
}

// ─── Events ─────────────────────────────────────────────────────────────────

HeldRescheduleResult
CvodeSimulator::Impl::HeldHost::reschedule(double t_now, double t_end, const double *x,
                                           const double *s, const std::vector<int> &fired_events,
                                           bool with_future, const std::vector<int> &placed) {
    if (!plan_.reschedule_fn)
        return {};
    const std::vector<double> state(x, x + n_);
    std::vector<double> sens;
    if (columns_ != nullptr && with_future && s != nullptr)
        sens.assign(s, s + static_cast<std::size_t>(n_) * columns_->names().size());
    return plan_.reschedule_fn(t_now, t_end, state, sens, fired_events, with_future, placed);
}

void CvodeSimulator::Impl::HeldHost::note_event_on_surface(double t, const double *x,
                                                           int fired_ei) {
    if (n_roots() == 0)
        return;
    restore_nominal();
    const auto &events = model_.events();
    if (fired_ei < 0 || static_cast<std::size_t>(fired_ei) >= events.size())
        return;
    const auto &assigned = events[static_cast<std::size_t>(fired_ei)].assignments;
    if (assigned.empty())
        return;
    const auto &surfaces = roots_->plan->roots;
    if (rest_arrived_.size() != surfaces.size())
        rest_arrived_.assign(surfaces.size(), 0);
    for (std::size_t r = 0; r < surfaces.size(); ++r) {
        if (rest_arrived_[r] == 0)
            continue;
        const bool reads_an_assigned_species =
            std::any_of(surfaces[r].gx.begin(), surfaces[r].gx.end(), [&](const HeldPartial &gx) {
                return std::any_of(assigned.begin(), assigned.end(),
                                   [&](const auto &a) { return a.first == gx.species; });
            });
        if (reads_an_assigned_species &&
            held_eval_root(model_, roots_, static_cast<int>(r), t, x) == 0.0)
            rest_arrived_[r] = 0;
    }
}

} // namespace bngsim
