// The parts of a held run, put together: for a run (held_run.cpp), and for the march to a steady
// state (held_march.cpp).

#pragma once

#include "held_comparisons.hpp"
#include "held_ends.hpp"
#include "held_events.hpp"
#include "held_host.hpp"
#include "held_integrator.hpp"
#include "held_slides.hpp"

#include <optional>
#include <string>
#include <vector>

namespace bngsim {

// The parts of a held run above CVODES, the same in a plain run and in one with columns:
// the branch slots, the compiled root functions, the events, the host and the integrator,
// each given the others it reads. The root functions are CVODES' own until this ends.
class CvodeSimulator::Impl::HeldRunParts {
  public:
    // `before` is what the run it goes on from left (null: none). `sens` is null in a plain run;
    // `names` are its columns, for the refusals.
    HeldRunParts(Impl &impl, const HeldSolver &solver, const HeldPlan &plan,
                 const SolverOptions &opts, double t_start, const std::vector<double> &t_out,
                 WallClockBudget &budget, HeldRows &rows, const NetworkModel::EventCarry *before,
                 SensitivityState *sens = nullptr, std::vector<std::string> names = {});

    // Where the run ended: its last row, or where `ends` ended it before that. `before_jump` as
    // held::run has it.
    held::RunEnd run(const std::vector<double> &t_out, HeldEnds &ends,
                     const std::vector<double> *before_jump = nullptr) {
        if (!ends.any())
            return held::run(*integ_, *host_, plan_, t_out, nullptr, before_jump);
        ends.attach(*integ_);
        return held::run(*integ_, *host_, plan_, t_out, &ends, before_jump);
    }
    CvodesIntegrator &integrator() { return *integ_; }
    double time() const { return integ_->time(); }
    HeldHost &host() { return *host_; }
    // The value of each branch slot. A caller that writes them tells the integrator so
    // (parameters_changed).
    std::vector<double> &branches() { return branches_; }
    const std::vector<double> &branches() const { return branches_; }
    // The columns of the run that are one-sided from some instant on.
    const std::vector<Result::OneSidedSwitch> &one_sided() const { return columns_->one_sided(); }
    HeldSlides *slides() { return slides_.has_value() ? &*slides_ : nullptr; }
    // Leaves the events' state for a run that goes on from `t`. False: there are no events.
    bool publish_event_carry(double t) {
        if (events_.has_value())
            events_->publish_carry(t);
        return events_.has_value();
    }

  private:
    // Takes the root functions out of CVODES.
    struct RootsInCvodes {
        const HeldSolver &solver;
        bool installed = false;
        ~RootsInCvodes() {
            solver.data.held_roots = nullptr;
            solver.data.held_restart_limit = nullptr;
            solver.data.held_slides = nullptr;
            if (installed)
                CVodeRootInit(solver.mem, 0, nullptr);
        }
    };
    void put_roots_in_cvodes();
    void go_on_sliding(NetworkModel &model, double t_start, const NetworkModel::EventCarry &before);

    const HeldSolver solver_;
    const HeldPlan &plan_;
    std::vector<double> branches_;
    std::optional<HeldRootRuntime> roots_;
    std::optional<HeldComparisons> comparisons_;
    std::optional<HeldSlides> slides_; // a plain run's, where it has surfaces
    std::optional<HeldEventRuntime> events_;
    std::optional<HeldColumnsHost> columns_;
    std::optional<HeldHost> host_;
    std::optional<CvodesIntegrator> integ_;
    RootsInCvodes in_cvodes_{solver_};
};

} // namespace bngsim
