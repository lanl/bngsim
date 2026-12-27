// What ends a held run before its last row (held_ends.hpp).

#include "held_ends.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace bngsim {

CvodeSimulator::Impl::HeldEnds::HeldEnds(Impl &impl, const HeldSolver &solver,
                                         const SolverOptions &opts, const HeldRows &rows,
                                         const std::vector<double> &observables)
    : model_(impl.model), opts_(opts), rows_(rows), row_observables_(observables),
      // An event still to fire can move a state that stands still. So can a switch of the clock,
      // and whether the model has one is for the caller to ask of the model as it was written
      // (NetworkModel::state_reads_clock): in this copy each is a slot, which reads no clock.
      steady_(opts.steady_state && impl.model.n_events() == 0),
      steady_tol_(opts.steady_state_tol > 0.0 ? opts.steady_state_tol : solver.atol),
      columns_tol_(std::min(steady_tol_, solver.atol)),
      flows_(static_cast<std::size_t>(impl.model.n_species())),
      observables_(static_cast<std::size_t>(impl.model.n_observables())) {
    validate_stop_roots(opts, model_.n_species(), model_.n_observables());
}

void CvodeSimulator::Impl::HeldEnds::attach(CvodesIntegrator &integ) {
    integ_ = &integ;
    if (!opts_.stop_roots.empty())
        integ.watch(
            [this](double t, const double *x) { return may_hold(t, x) && between_rows(t, x); });
}

bool CvodeSimulator::Impl::HeldEnds::on_row(int i, double t) {
    next_row_ = i + 1;
    if (steady_ && i > 0 && at_rest(t)) {
        reached_ = true;
        return true;
    }
    if (!opts_.stop_check)
        return false;
    return opts_.stop_check(i, t, rows_.last(), model_.n_species(), row_observables_.data(),
                            model_.n_observables(), /*at_root=*/false);
}

bool CvodeSimulator::Impl::HeldEnds::between_rows(double t, const double *x) {
    if (!opts_.stop_check)
        return false;
    for (std::size_t j = 0; j < observables_.size(); ++j)
        observables_[j] = model_.observable_total(j, x);
    return opts_.stop_check(next_row_, t, x, model_.n_species(), observables_.data(),
                            model_.n_observables(), /*at_root=*/true);
}

bool CvodeSimulator::Impl::HeldEnds::may_hold(double t, const double *x) {
    return std::any_of(opts_.stop_roots.begin(), opts_.stop_roots.end(), [&](const StopRoot &root) {
        const double g = stop_root_value(root, t, x, model_, stack_);
        return std::isnan(g) || (g == 0.0 ? root.at_zero : g) * root.holds > 0.0;
    });
}

bool CvodeSimulator::Impl::HeldEnds::at_rest(double t) {
    integ_->flows_as_they_stand(t, rows_.last(), flows_.data());
    double sum_sq = 0.0;
    for (const double f : flows_)
        sum_sq += f * f;
    residual_ = std::sqrt(sum_sq) / static_cast<double>(flows_.size());
    return residual_ < steady_tol_ && integ_->columns_at_rest(columns_tol_);
}

void CvodeSimulator::Impl::HeldEnds::report(Result &result) const {
    if (!steady_)
        return;
    result.solver_stats().steady_state_reached = reached_;
    result.solver_stats().steady_state_residual = residual_;
}

} // namespace bngsim
