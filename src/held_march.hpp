// The held engine under the steady-state solver (contract G12, issue #2058): its integrator, which
// is a held run taken a step at a time, and the branches the solver's own evaluations are read on.

#pragma once

#include "bngsim/held.hpp"
#include "cvode_impl.hpp"
#include "held_loop.hpp"
#include "held_run_parts.hpp"
#include "steady_march.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace bngsim {

// A held run from a state, on a clock of its own that starts at 0, taken a step at a time. It is
// set up as run_held_columns sets up a run, with no columns and no rows.
class CvodeSimulator::Impl::HeldMarch {
  public:
    // To `end` at most, which the plan is for. `x` is the state, and `before` the slides it is on
    // (null: none). The run is on its first branches when this returns.
    HeldMarch(Impl &impl, std::shared_ptr<const HeldPlan> plan, double end,
              std::shared_ptr<const SolverOptions> opts, const std::vector<double> &x,
              const NetworkModel::EventCarry *before);
    ~HeldMarch();
    HeldMarch(const HeldMarch &) = delete;
    HeldMarch &operator=(const HeldMarch &) = delete;

    // The run. The slots hold own_branches() where it is stepped or started again.
    double time() const { return parts_->time(); }
    double end() const { return t_out_.back(); }
    const double *state() { return parts_->integrator().state(); }
    // Goes to the next step or to the next place something changes, at most to `tout`. Whether it
    // reached `tout`.
    bool step(double tout);
    // Starts again where it stands, with no history.
    void restart();
    void allow_error_test_failures(int n) { CVodeSetMaxErrTestFails(cvode_mem_, n); }

    bool stepped() const { return stepped_; }
    long instants() const { return loop_->instants(); }
    long crossings() const { return loop_->crossings(); }
    long steps() const { return counts_.closed.steps + open().steps; }
    long rhs_evals() const { return counts_.closed.rhs_evals + open().rhs_evals; }

    // The branches.
    const HeldPlan &plan() const { return *plan_; }
    const SolverOptions &options() const { return *opts_; }
    held::Host &host() { return parts_->host(); }
    HeldSlides *slides() { return parts_->slides(); }
    bool sliding() { return slides() != nullptr && slides()->any(); }
    const std::vector<double> &branches() const { return parts_->branches(); }
    // Has the slots hold `values`, on the model too, which another march may have moved.
    void set_branches(const std::vector<double> &values);
    // Those the run itself left, which step() and restart() go on from.
    const std::vector<double> &own_branches() const { return own_; }
    void set_own_branches() { set_branches(own_); }

    // The switches the plan's clocks turn that the right-hand side reads, and the values they have
    // yet to take together after `t`. None where there are more than kMostAhead.
    static constexpr std::size_t kMostAhead = 1000;
    const std::vector<int> &scheduled_slots();
    std::optional<std::vector<const std::vector<double> *>> values_after(double t);

  private:
    // What a run counts on its simulator, kept here between this one's steps, so that the marches
    // of one solve each have their own.
    struct Counts {
        SegmentCounters closed;
        long reinits = 0;
        long jac_rhs_evals = 0;
        long blas_factor_base = 0;
        void exchange(Impl &impl);
    };
    class OnTheSimulator;
    struct NoRows final : HeldRows {
        using HeldRows::HeldRows;
        void record(int, double, const double *) override {}
    };
    // The values scheduled_slots() take together, and the last instant that leaves them so.
    struct Ahead {
        std::vector<int> slots;
        std::vector<std::pair<std::vector<double>, double>> values;
        bool too_many = false;
    };
    const Ahead &ahead();
    SegmentCounters open() const { return impl_.read_segment_counters(cvode_mem_); }
    void set_up(const std::vector<double> &x, const NetworkModel::EventCarry *before);

    Impl &impl_;
    const std::shared_ptr<const HeldPlan> plan_;
    const std::shared_ptr<const SolverOptions> opts_;
    const std::vector<double> t_out_;
    Counts counts_;
    // As run_held_columns declares them: what is built last is taken down first.
    WallClockBudget budget_;
    SunContextGuard ctx_;
    NVectorGuard y_;
    CvodeMemGuard cvode_mem_;
    CvodeUserData user_data_;
    std::vector<double> codegen_param_buf_;
    SUNMatrixGuard A_;
    SUNLinSolGuard LS_;
    NoRows rows_;
    std::optional<HeldRunParts> parts_;
    std::optional<held::Loop> loop_;
    std::vector<double> own_;
    bool stepped_ = false;
    std::optional<Ahead> ahead_;
};

// The held engine as the steady-state solver is given it, for one solve.
//
// It stands on a march: the last one the solver stepped, or started. The solver's evaluations read
// the model's slots, which hold that march's branches, or those agree_at() moved them to.
class CvodeSimulator::Impl::HeldMarchEngine final : public SteadyMarchEngine {
  public:
    HeldMarchEngine(Impl &impl, HeldPlanFrom plan_from)
        : impl_(impl), plan_from_(std::move(plan_from)) {}

    std::unique_ptr<SteadyStepper> stepper(const SteadyStateOptions &opts, bool quiet) override;
    std::uint64_t generation() const override { return generation_; }
    bool sliding() const override { return on_ != nullptr && on_->sliding(); }
    void flows(const double *y, double *f) override;
    std::shared_ptr<const Standing> standing() const override;
    void stand(const std::shared_ptr<const Standing> &at) override;
    void stand_at_start(const double *y, const SteadyStateOptions &opts, bool quiet) override;
    bool agree_at(const double *y) override;
    bool on_all_ahead(const double *y, const std::function<bool()> &holds) override;
    const double *outputs(const double *y, std::size_t n,
                          const std::function<const double *()> &read) override;
    void add_reads(std::vector<std::vector<int>> &read_by) const override;
    std::vector<int> surfaces_at(const double *y, bool in_rhs) override;
    double surface(int r, const double *y, std::vector<double> *gradient) override;
    void stand_beside(int r, const double *y, bool above) override;
    std::string name(int r) const override;
    std::string name_of_the_slide() const override;

  private:
    friend class HeldStepper;
    struct On final : Standing {
        std::shared_ptr<HeldMarch> march;
        std::vector<double> branches;
        bool same_branches(const Standing &other) const override;
    };

    // A march from `x`, on which the engine then stands. `slides_on`: with the slides it stood on.
    std::shared_ptr<HeldMarch> start(const std::vector<double> &x, const SteadyStateOptions &opts,
                                     bool quiet, bool slides_on);
    std::shared_ptr<const SolverOptions> settings(const SteadyStateOptions &opts, bool quiet);
    void stand_on(const std::shared_ptr<HeldMarch> &march, const std::vector<double> &branches);
    // `march` has taken a step.
    void note_a_step(const std::shared_ptr<HeldMarch> &march);
    // Sets each switch the signs at `y` give another side of: to within the root finder's tolerance
    // for one the right-hand side reads, or, `as_written`, to the bit.
    void set_by_signs(const double *y, bool as_written);
    // How far off surface `r` the root finder takes `y` to be on it.
    double tolerance_of(int r, const double *y);

    Impl &impl_;
    const HeldPlanFrom plan_from_;
    std::shared_ptr<HeldMarch> on_;
    long changes_ = 0; // the crossings and instants it had taken when it was last looked at
    std::uint64_t generation_ = 1;
    std::shared_ptr<const SolverOptions> settings_; // the last, for the marches that share them
    // Of a march not stepped yet, the state it starts from.
    std::vector<double> starts_from_;
    std::vector<double> outputs_;
};

} // namespace bngsim
