// The held engine's integrator: CVODES as held::run steps it (integrator.hpp), in a plain
// run and in one that carries forward-sensitivity columns.

#pragma once

#include "cvode_impl.hpp"
#include "held_columns.hpp"
#include "held_engine.hpp"
#include "held_first_flows.hpp"
#include "held_normal.hpp"
#include "held_roots.hpp"
#include "held_screen.hpp"
#include "integrator.hpp"

#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace bngsim {

// CVODES behind the held loop's Integrator interface. The one class serves both kinds of
// run: a plain run has no columns (columns_ is null), and is stepped on the warm cache as
// run_warm steps it; a run with columns is built and stepped as run() builds and steps a
// sensitivity run. So a plan with no instants, no stops and no roots gives the previous
// engine's numbers to the bit. Settings are the caller's; counters are CVODES' own, banked
// across restarts by reinit_cvode and read by record_solver_stats.
//
// CVODES' time starts at 0 at each restart (SolverClock, issue #1836), and at the run's start. In
// here `t` is a time of the run, and `u` one of CVODES': every step, root and stop is told on
// CVODES' clock, and the loop is told the run's time there.
//
// With no roots, each stretch is CVODES' own CV_NORMAL. With roots (issue #2055), CVODES is
// stepped one step at a time, and each step is screened (HeldStepScreen) before the run
// moves past it. CVODES then stands ahead of the run, at u_internal_: a row before that is
// read from the last step, and a root the run has not reached yet is kept (pending_).
//
// With a watch (issue #2489), CVODES is stepped one step at a time too, and the watch is
// asked along each step before the next is taken. It takes the steps it takes with none, so
// every row before a stop is the one the run without the watch has, to the bit.
class CvodeSimulator::Impl::CvodesIntegrator final : public Integrator {
  public:
    // `roots` and `columns` may be null.
    CvodesIntegrator(Impl &impl, const HeldSolver &solver, WallClockBudget &budget, double t0,
                     double t_end, HeldRootRuntime *roots, const std::vector<double> *branches,
                     std::unique_ptr<HeldColumns> columns);
    ~CvodesIntegrator() override { solver_.data.clock = {}; }
    CvodesIntegrator(const CvodesIntegrator &) = delete;
    CvodesIntegrator &operator=(const CvodesIntegrator &) = delete;

    int size() const override { return n_; }
    int columns() const override { return columns_ ? columns_->count() : 0; }
    double relative_tolerance() const override { return solver_.rtol; }
    double time() const override { return t_now_; }
    double *state() override { return N_VGetArrayPointer(solver_.y); }
    const double *sensitivities() override;
    void sensitivities_at(const double *x, std::vector<double> &s) override;

    AdvanceResult advance(double tout, double stop) override;
    // From now on advance() returns after each step, and takes none past `tout`: for the march to
    // a steady state (held_march.cpp), which asks after each whether the state is at rest. In a
    // plain run alone.
    void take_single_steps() { single_steps_ = true; }
    // From now on advance() returns Stopped at the first time `starts` holds, as it finds it on
    // the solver's own steps: asked at the middle and at the end of each, and where it holds at
    // one of them, narrowed down between there and the time before to two doubles side by side.
    // Before the run begins, and not with single steps.
    void watch(std::function<bool(double, const double *)> starts);
    // From now on `look` gets the end of each step that the run goes on from, where it screens for
    // crossings and there was none.
    void show_steps(std::function<void(double, const double *)> look) { look_ = std::move(look); }
    void restart(double t, const double *x, const double *s) override;
    bool flows_ahead(std::vector<double> &f) override;
    bool goes_on_over(const std::vector<double> &before) override;

    // The band the warm path takes a row inside before its first step
    // (near_output; issue #1501), after any restart. From a restart CVODES can step any
    // distance, but from one that is given its first step (set_first_steps) no shorter than that.
    bool too_close(double t) const override {
        return !stepped_ && (t <= t_restart_ || in_the_band(t_restart_, t)) &&
               !(solver_.data.clock.moved() && first_steps_.empty() && moves_by(t_restart_, t));
    }

    bool flows(double t, const double *x, double *f, const double *s, double *fs) override;
    void flows_as_they_stand(double t, const double *x, double *f) override;
    std::vector<char> columns_in_frames(double t) const override;
    void flows_with_scale(double t, const double *x, double *f, double *f_scale,
                          std::size_t *f_terms) override;
    void parameters_changed() override;

    void set_restart_limit(double t, const double *x, const double *f_limit) override;
    void set_first_steps(std::vector<held::FirstStep> steps) override {
        first_steps_ = std::move(steps);
    }
    bool set_columns_start(double t, const double *x, const double *s, const double *fs,
                           std::exception_ptr refusal) override {
        return columns_ != nullptr && start_.set(t, own(t), x, s, fs, std::move(refusal));
    }
    bool set_columns_opening(double t, const double *x, const ColumnsOpening &opening,
                             std::exception_ptr refusal) override {
        return columns_ != nullptr && start_.open(t, own(t), x, opening, std::move(refusal));
    }
    bool watch_columns_start(double t, const double *x, const std::vector<int> &species,
                             std::exception_ptr refusal) override {
        return columns_ != nullptr && start_.watch(t, own(t), x, species, std::move(refusal));
    }
    void refuse_unresolved_start() override { start_.refuse_if_unresolved(); }
    const HeldRestartLimit *restart_limit_ptr() const { return &restart_limit_; }

    bool frame_owns(int column, double rate) const override {
        return columns_ != nullptr && columns_->frames().owns(column, rate);
    }

    // The end of the run: the columns at time() in CVODES' own array, for the carried
    // seed, and every frame left.
    void finish();

    // Whether every column stands still at time(), as the previous engine asks it for its stop at a
    // steady state (issue #1516): the norm of its rate, over the number of species, is under
    // `tol`. One whose rate CVODES cannot read does not.
    bool columns_at_rest(double tol);

  private:
    // A time to go to. Where the run has no such time (the end of an opening, which can be over
    // before the run's next double), `t` is nan.
    struct Goal {
        double t = 0.0;
        double u = 0.0;
    };
    // Time `t` of the run on CVODES' clock: where the run stands, if `t` is the time it stands at.
    double own(double t) const { return t == t_now_ ? u_now_ : solver_.data.clock.own(t); }
    double time_of(double u) const { return solver_.data.clock.time(u); }
    double time_of(const Goal &goal) const { return std::isnan(goal.t) ? time_of(goal.u) : goal.t; }
    Goal goal_at(double t) const { return {t, own(t)}; }
    // goal_at(t_end_), which each step asks for.
    Goal run_end() const { return {t_end_, t_end_ == t_now_ ? u_now_ : u_end_}; }
    // The nearer of the two step_toward() was given.
    const Goal &target() const { return stop_.u < row_.u ? stop_ : row_; }
    // The next stop, or the run's end: no row, but where one is past both.
    Goal horizon() const {
        const Goal last = std::isfinite(stop_.u) ? stop_ : run_end();
        return last.u < target().u ? target() : last;
    }
    bool first_since_a_restart() const { return !stepped_ && solver_.data.clock.moved(); }
    // The time CVODES is given to go to for its next step: the first where roots are looked for,
    // the other where none are.
    double goal_to_the_horizon();
    double goal_to_the_target();
    // Whether `u`, on CVODES' last step, comes after target().
    bool past_the_target(double u) const {
        return u > target().u || time_of(u) > time_of(target());
    }
    void stand_at(const Goal &goal) {
        t_now_ = time_of(goal);
        u_now_ = goal.u;
    }
    // Whether `t` is so soon after `from` that CVODES, with the run's clock, could not step there,
    // and whether the state in CVODES' vector moves over that distance.
    static bool in_the_band(double from, double t) { return t - from < near_output(from, t); }
    bool moves_by(double from, double t) const {
        return moves_inside_the_roundoff(impl_.model, from, solver_.y, t, solver_.rtol,
                                         solver_.atol, solver_.atol_v);
    }

    // A step CVODES took to `end`. With `at_root`, it stopped at a root of its own on the
    // way there, at `u_root`; with `at_stop`, at the stop, which `end` can be a few
    // doubles short of.
    struct Step {
        double end;
        double length;
        double root_tol;
        bool at_root;
        double u_root;
        bool at_stop;
    };
    // A root at `u` and the run there, the columns only in a run that has them.
    struct Root {
        double u = 0.0;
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
    Goal columns_stop() const;
    void take_columns_stop(const Goal &at);
    // Takes the first of the steps set_first_steps() gave that ends short of `t`.
    void take_first_step(double t);
    // To the nearer of `row` and `stop`: target(). CVODES is given `stop`, and steps over the row.
    AdvanceResult step_toward(const Goal &row, const Goal &stop) {
        row_ = row;
        stop_ = stop;
        if (screen_)
            return step_to_rooted();
        return watch_ ? step_to_watched() : step_to();
    }

    // With no roots.
    AdvanceResult step_to();
    void refuse_an_output_outside_the_step(double u) const;
    // The same with a watch: the steps step_to() has CVODES take, one at a time.
    AdvanceResult step_to_watched();
    void take_watched_step(int &standing_still);

    // With a watch. Whether it starts to hold after u_watched_ and by `to`, on CVODES' last
    // step, and before the row and `instant`, where the loop asks: the run then stands there.
    // It is asked up to `to` from here on.
    bool stops_by(double to, double instant);
    bool stops_by(double to) { return watch_ && stops_by(to, own(next_instant_)); }
    static AdvanceResult stopped() { return AdvanceResult{AdvanceOutcome::Stopped, {}, 0.0}; }
    // The state at `u` on CVODES' last step, or at its end.
    const double *state_on_step(double u);

    // Counts a step that ended at `end`: too many in a row that do not move the time are
    // refused, and so are too many that are too short for the state to move, as `steps` from `from`
    // to `end` may be.
    bool too_short_for_long(double from, double end, int steps);
    bool crept_for_long(double end);
    static SolverFailure stalled(double t, long long steps);
    void count_a_step(bool moved, double end, int &standing_still);

    // With roots.
    AdvanceResult step_to_rooted();
    Step take_step(bool ladder, int &standing_still);
    std::optional<Root> root_on(const Step &step);
    std::optional<Root> root_on_the_rest(double root_tol);
    void screened_to_the_end();
    void screened_to(double u);
    Root root_at(double u, std::vector<RootHit> hits, double root_tol, const double *x);
    // The run stands on `root`, or, where target() comes first, there, and the root is kept.
    AdvanceResult deliver(Root root);
    AdvanceResult stand_on(Root root);
    // The run stands at target(), at the end of CVODES' last step or before it.
    AdvanceResult row_at_target() { return row_at_target(target().u); }
    // The same with the state at `read_at`, where a time within rounding of it stands for it.
    AdvanceResult row_at_target(double read_at);
    void go_on_from_the_end_of_the_step();
    // Whether the end of CVODES' last step is far enough past `u` for CVODES to tell the two apart.
    bool ends_past(double u) const;
    // A root of the last step was stood on or passed at `u`: that of `hit`, or one that leaves no
    // branch.
    void count_a_crossing(const RootHit &hit, double u);
    struct Crossings;
    bool came_back(Crossings &c, const RootHit &hit, double u, double gap);
    // How many times one root may be crossed in a stretch of `length` from u_internal_: by the
    // shorter of the two times between its last crossings, and by more than that, in proportion,
    // once it has not been crossed for longer than the longer of them.
    double crossings_in(double length) const;
    void forget_the_step();
    // Whether one root has been crossed too often on the last step for the run to go on with no
    // restart (kHeldCrossingsPassed).
    bool crossed_too_often() const { return most_crossed_ > held::kHeldCrossingsPassed; }
    // Takes CVODES, which stopped at a root inside its last step, to the end of that step with its
    // history. False where it has to restart there.
    bool pass_the_root();

    void set_stop();
    void check_budget() {
        if (budget_.active())
            budget_.check();
    }
    [[noreturn]] void fail(int flag);
    // CVODES restarted where it stands at `u`, at time `t` of the run, and its clock with it.
    void reinit(double t, double u);
    void count_from_the_start(double t0);
    void begin_at(double t, double u);
    void restart_at(double t, double u, const double *x, const double *s);
    bool reached_where_it_stands();

    Impl &impl_;
    const HeldSolver solver_;
    WallClockBudget &budget_;
    int n_;
    double t_end_;
    double u_end_; // on the solver's clock
    HeldRootRuntime *roots_;
    const std::vector<double> *branches_;
    std::unique_ptr<HeldColumns> columns_;
    std::optional<HeldStepScreen> screen_; // only where the run has roots
    HeldRestartLimit restart_limit_;
    std::vector<held::FirstStep> first_steps_;
    HeldColumnStart start_;

    // Where the run stands and where it last restarted, how far its steps have been screened,
    // and where CVODES stands, with the state there.
    double t_now_;
    double u_now_;
    double t_restart_;
    double u_scanned_;
    double u_internal_;
    std::vector<double> x_internal_;
    // What step_toward() goes to.
    Goal row_;
    Goal stop_;
    // A step has been taken since the last restart.
    bool stepped_ = false;
    bool soon_ = false; // whether the last restart came soon after the one before it
    unsigned soon_restarts_ = 0;
    // The steps in a row, up to the last, that were too short for the state to move.
    long long too_short_ = 0;
    // The steps since the time `from`, and those in a row before it that only crept.
    struct Creep {
        double from = 0.0;
        long steps = 0;
        long crept = 0;
    } creep_;
    // CVODES stopped at a root inside its last step, and has not been restarted.
    bool mid_step_ = false;
    std::optional<Root> pending_;
    // The crossings of each root: the switch surfaces, the events, and last the roots that leave no
    // branch. When the last one was, the two times between the last three, the partials at the
    // last, and how many there were on the last step. The start of the run stands for the one
    // before the first until there is a second: a run can start just before a crossing. A time
    // after which the run only came back (came_back) is not one of the two either.
    struct Crossings {
        explicit Crossings(double start) : last(start) {}
        double last;
        double gap = std::numeric_limits<double>::infinity();
        double gap_before = std::numeric_limits<double>::infinity();
        HeldNormal normal;
        std::size_t times = 0;
        int on_step = 0;
    };
    std::vector<Crossings> crossings_;
    int most_crossed_ = 0;
    // The root functions at the end of the last step when flows_ahead() was asked, and as CVODES is
    // to take them there.
    std::vector<double> g_ahead_;
    bool single_steps_ = false;
    std::function<void(double, const double *)> look_;
    bool look_at_end_ = false; // its last step passed a row, and is to be looked at yet

    // The watch, how far the run has been asked, and the row and the next stop that advance()
    // was given.
    std::function<bool(double, const double *)> watch_;
    double u_watched_;
    double next_row_ = std::numeric_limits<double>::infinity();
    double next_instant_ = std::numeric_limits<double>::infinity();
    NVectorGuard watched_state_;
    // Where CVODES would have returned last had step_to() called it (CV_ONE_STEP returns the end
    // of a step it has not returned yet with no step taken).
    double u_returned_;
};

} // namespace bngsim
