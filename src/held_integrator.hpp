// The held engine's integrator: CVODES as held::run steps it (integrator.hpp), in a plain
// run and in one that carries forward-sensitivity columns.

#pragma once

#include "cvode_impl.hpp"
#include "held_columns.hpp"
#include "held_roots.hpp"
#include "held_screen.hpp"
#include "integrator.hpp"

#include <exception>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace bngsim {

// CVODES behind the held loop's Integrator interface. The one class serves both kinds of
// run: a plain run has no columns (columns_ is null), and is stepped on the warm cache as
// run_warm steps it; a run with columns is built and stepped as run() builds and steps a
// sensitivity run. So a plan with no instants, no stops and no roots gives today's
// engine's numbers to the bit. Settings are the caller's; counters are CVODES' own, banked
// across restarts by reinit_cvode and read by record_solver_stats.
//
// With no roots, each stretch is CVODES' own CV_NORMAL. With roots (issue #2055), CVODES is
// stepped one step at a time, and each step is screened (HeldStepScreen) before the run
// moves past it. CVODES then stands ahead of the run, at t_internal_: a row before that is
// read from the last step, and a root the run has not reached yet is kept (pending_).
class CvodeSimulator::Impl::CvodesIntegrator final : public Integrator {
  public:
    // `roots` and `columns` may be null.
    CvodesIntegrator(Impl &impl, const HeldSolver &solver, WallClockBudget &budget, double t0,
                     double t_end, HeldRootRuntime *roots, const std::vector<double> *branches,
                     std::unique_ptr<HeldColumns> columns);

    int size() const override { return n_; }
    int columns() const override { return columns_ ? columns_->count() : 0; }
    double relative_tolerance() const override { return solver_.rtol; }
    double time() const override { return t_now_; }
    double *state() override { return N_VGetArrayPointer(solver_.y); }
    const double *sensitivities() override;

    AdvanceResult advance(double tout, double stop) override;
    // From now on advance() returns after each step, and takes none past `tout`: for the march to
    // a steady state (held_march.cpp), which asks after each whether the state is at rest. In a
    // plain run alone.
    void take_single_steps() { single_steps_ = true; }
    void restart(double t, const double *x, const double *s) override;

    // The band the warm path takes a row inside before its first step
    // (near_output; issue #1501), after any restart.
    bool too_close(double t) const override {
        return !stepped_ && (t <= t_restart_ || t - t_restart_ < near_output(t_restart_, t));
    }

    bool flows(double t, const double *x, double *f, const double *s, double *fs) override;
    void flows_as_they_stand(double t, const double *x, double *f) override;
    std::vector<char> columns_in_frames(double t) const override;
    void flows_with_scale(double t, const double *x, double *f, double *f_scale,
                          std::size_t *f_terms) override;
    void parameters_changed() override;

    void set_restart_limit(double t, const double *x, const double *f_limit) override;
    bool set_columns_start(double t, const double *x, const double *s, const double *fs,
                           std::exception_ptr refusal) override {
        return columns_ != nullptr && start_.set(t, x, s, fs, std::move(refusal));
    }
    bool set_columns_opening(double t, const double *x, const ColumnsOpening &opening,
                             std::exception_ptr refusal) override {
        return columns_ != nullptr && start_.open(t, x, opening, std::move(refusal));
    }
    bool watch_columns_start(double t, const double *x, const std::vector<int> &species,
                             std::exception_ptr refusal) override {
        return columns_ != nullptr && start_.watch(t, x, species, std::move(refusal));
    }
    void refuse_unresolved_start() override { start_.refuse_if_unresolved(); }
    const HeldRestartLimit *restart_limit_ptr() const { return &restart_limit_; }

    bool frame_owns(int column, double rate) const override {
        return columns_ != nullptr && columns_->frames().owns(column, rate);
    }

    // The end of the run: the columns at time() in CVODES' own array, for the carried
    // seed, and every frame left.
    void finish();

  private:
    // A step CVODES took to `end`. With `at_root`, it stopped at a root of its own on the
    // way there, at `t_root`; with `at_stop`, at the stop, which `end` can be a few
    // doubles short of.
    struct Step {
        double end;
        double length;
        double root_tol;
        bool at_root;
        double t_root;
        bool at_stop;
    };
    // A root at `t` and the run there, the columns only in a run that has them.
    struct Root {
        double t = 0.0;
        double root_tol = 0.0;
        std::vector<RootHit> hits;
        std::vector<double> x;
        std::vector<double> s;
    };

    void flows_with_scale_as_set(double t, const double *x, double *f, double *f_scale,
                                 std::size_t *f_terms);

    AdvanceResult advance_with_columns(double tout, double stop);
    // The columns' own next stop: the frames', or the end of an opening
    // (set_columns_opening), where their right-hand side bends. Not past time() when
    // there is none.
    double columns_stop() const;
    void take_columns_stop(double at);
    AdvanceResult step_toward(double tout, double stop) {
        return screen_ ? step_to_rooted(tout, stop) : step_to(tout, stop);
    }

    // With no roots.
    AdvanceResult step_to(double tout, double stop);
    void refuse_an_output_outside_the_step(double t) const;

    // With roots.
    AdvanceResult step_to_rooted(double tout, double stop);
    Step take_step(double target, double horizon, bool ladder, int &standing_still);
    std::optional<Root> root_on(const Step &step);
    std::optional<Root> root_on_the_rest(double root_tol);
    void screened_to_the_end();
    void screened_to(double t);
    Root root_at(double t, std::vector<RootHit> hits, double root_tol, const double *x);
    AdvanceResult deliver(Root root, double target);
    AdvanceResult stand_on(Root root);
    AdvanceResult row_at(double target);
    void go_on_from_the_end_of_the_step();

    void set_stop(double stop);
    void check_budget() {
        if (budget_.active())
            budget_.check();
    }
    [[noreturn]] void fail(int flag, double target);
    void reinit(double t);
    void begin_at(double t);
    bool reached_where_it_stands(double target, double horizon);

    Impl &impl_;
    const HeldSolver solver_;
    WallClockBudget &budget_;
    int n_;
    double t_end_;
    HeldRootRuntime *roots_;
    const std::vector<double> *branches_;
    std::unique_ptr<HeldColumns> columns_;
    std::optional<HeldStepScreen> screen_; // only where the run has roots
    HeldRestartLimit restart_limit_;
    HeldColumnStart start_;

    // Where the run stands, where it last restarted, how far its steps have been screened,
    // and where CVODES stands, with the state there.
    double t_now_;
    double t_restart_;
    double t_scanned_;
    double t_internal_;
    std::vector<double> x_internal_;
    // A step has been taken since the last restart.
    bool stepped_ = false;
    // CVODES stopped at a root inside its last step, and has not been restarted.
    bool mid_step_ = false;
    std::optional<Root> pending_;
    bool single_steps_ = false;
};

} // namespace bngsim
