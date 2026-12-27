// What ends a held run before its last row: a stop condition (issue #2018), and the stop at a
// steady state (BNG2's `run_network -c`).

#pragma once

#include "cvode_impl.hpp"
#include "held_engine.hpp"
#include "held_host.hpp"
#include "held_integrator.hpp"

#include <vector>

namespace bngsim {

// A stop condition is asked at each row, of the state the row reports, and where one starts to
// hold between two rows: at each instant, of the state all that happens there leaves, and along
// the solver's steps (contract G7 step 8, D18). Only a condition with a root function, a
// comparison or a number, is looked for along the steps: another is asked at the rows and the
// instants alone. The steady state is asked at the rows after the first, ahead of the conditions,
// as today's engine asks it.
class CvodeSimulator::Impl::HeldEnds final : public held::Ends {
  public:
    // `observables`: those of the last row of `rows`.
    HeldEnds(Impl &impl, const HeldSolver &solver, const SolverOptions &opts, const HeldRows &rows,
             const std::vector<double> &observables);

    // Whether the run is to be asked anything.
    bool any() const { return steady_ || static_cast<bool>(opts_.stop_check); }
    // The integrator of the run, which then looks for the conditions along its steps.
    void attach(CvodesIntegrator &integ);

    bool on_row(int i, double t) override;
    bool between_rows(double t, const double *x) override;

    // What the result says of the steady state.
    void report(Result &result) const;

  private:
    // Whether the state, and every column, stands still at the last row, at `t`, by today's
    // engine's test and tolerances (issue #1516).
    bool at_rest(double t);
    // Whether one of the root functions is on the side its condition holds on, or has no value
    // there.
    bool may_hold(double t, const double *x);

    const NetworkModel &model_;
    const SolverOptions &opts_;
    const HeldRows &rows_;
    const std::vector<double> &row_observables_;
    CvodesIntegrator *integ_ = nullptr;
    const bool steady_;
    const double steady_tol_;
    const double columns_tol_;
    bool reached_ = false;
    double residual_ = 0.0;
    int next_row_ = 0; // the row the run is on its way to
    std::vector<double> flows_;
    std::vector<double> observables_;
    std::vector<double> stack_;
};

} // namespace bngsim
