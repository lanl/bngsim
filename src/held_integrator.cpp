// CVODES behind the held loop (held_integrator.hpp).

#include "held_integrator.hpp"

#include "held_engine.hpp"
#include "held_guard.hpp"
#include "held_slides.hpp"
#include "newton_guard.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bngsim {

// The doubles of a run's time are fine for rates that read it where they are no farther apart than
// this share of rtol times the run's length. A rate that changes over a hundredth of the run is
// then read to rtol.
static constexpr double kTimeIsFine = 0.01;

static const char *const while_integrating = "while integrating to the next output point or stop";

CvodeSimulator::Impl::CvodesIntegrator::CvodesIntegrator(Impl &impl, const HeldSolver &solver,
                                                         WallClockBudget &budget, double t0,
                                                         double t_end, HeldRootRuntime *roots,
                                                         const std::vector<double> *branches,
                                                         std::unique_ptr<HeldColumns> columns)
    : impl_(impl), solver_(solver), budget_(budget), n_(impl.model.n_species()), t_end_(t_end),
      u_end_(t_end), roots_(roots), branches_(branches), columns_(std::move(columns)),
      start_(restart_limit_, solver.data, n_, columns_ ? columns_->count() : 0), t_now_(t0),
      u_now_(t0), t_restart_(t0), u_scanned_(t0), u_internal_(t0),
      x_internal_(state(), state() + n_), u_watched_(t0), u_returned_(t0) {
    solver_.data.clock = {};
    count_from_the_start(t0);
    creep_.from = u_now_;
    if (roots_ != nullptr && roots_->n_cvode_roots > 0) {
        screen_.emplace(impl_, solver_, *roots_, columns_ ? &columns_->sens() : nullptr, t0, t_end);
        screen_->start_at(u_now_, state());
    }
    if (columns_)
        columns_->frames().plan_stop(t0);
}

// CVODES, which has taken no step, counts its time from 0 at the run's start, as it does from each
// restart (issue #1929). A stiff run takes its first steps far shorter than the doubles near its
// start are apart: 1e-17 from t = 42.
//
// Not where the rates read a time too coarse for them (kTimeIsFine). They get a double whatever the
// solver counts in, and the run is then off by more than its tolerances. On the run's own time it
// takes steps that do not move the clock, and that is what it warns of (RoundoffStepWarning). Nor
// where the time since the start is past the largest double.
void CvodeSimulator::Impl::CvodesIntegrator::count_from_the_start(double t0) {
    const double span = t_end_ - t0;
    if (t0 == 0.0 || !std::isfinite(span))
        return;
    const double farthest = std::max(std::fabs(t0), std::fabs(t_end_));
    const double spacing =
        std::nextafter(farthest, std::numeric_limits<double>::infinity()) - farthest;
    if (!(spacing <= kTimeIsFine * solver_.rtol * span) && impl_.run_reads_clock())
        return;
    const int flag = CVodeReInit(solver_.mem, 0.0, solver_.y);
    if (flag != CV_SUCCESS)
        throw std::runtime_error("CVodeReInit failed at the held run's start at t = " +
                                 std::to_string(t0) + ": flag " + std::to_string(flag));
    solver_.data.clock.restart(t0, t0);
    u_end_ = solver_.data.clock.own(t_end_);
    restart_guard_clock(solver_.mem, t0);
    u_now_ = u_scanned_ = u_internal_ = u_watched_ = u_returned_ = 0.0;
}

// ─── The run's state and right-hand side, as the loop asks for them ─────────

// Read once a time, at the end of advance(), before the loop flips a slot there.
const double *CvodeSimulator::Impl::CvodesIntegrator::sensitivities() {
    if (!columns_)
        return nullptr;
    return stepped_ ? columns_->read(u_now_, state()) : columns_->data();
}

void CvodeSimulator::Impl::CvodesIntegrator::sensitivities_at(const double *x,
                                                              std::vector<double> &s) {
    if (stepped_ && columns_->frames().any())
        columns_->read_on_step(u_now_, x, s);
    else
        Integrator::sensitivities_at(x, s);
}

bool CvodeSimulator::Impl::CvodesIntegrator::flows(double t, const double *x, double *f,
                                                   const double *s, double *fs) {
    flows_as_they_stand(t, x, f);
    // On a slide every corner's flow is read so already (HeldSlides::read_flows).
    const bool sliding = roots_ != nullptr && roots_->sliding();
    const double *read_at = x;
    if (!sliding && reread_below_zero(solver_.data, t, x, f))
        read_at = solver_.data.rhs_nonneg_scratch.data();
    return columns_ && s != nullptr && fs != nullptr && columns_->flows(t, x, read_at, f, s, fs);
}

// The interpreted right-hand side, at the parameters the run has: CVODES' own callbacks
// keep counts, which must not move outside a step.
void CvodeSimulator::Impl::CvodesIntegrator::flows_as_they_stand(double t, const double *x,
                                                                 double *f) {
    check_budget();
    if (columns_)
        impl_.restore_nominal_params(columns_->sens());
    if (roots_ != nullptr && roots_->sliding())
        roots_->slides->flows(t, x, f);
    else
        impl_.model.compute_derivs(t, x, f);
}

std::vector<char> CvodeSimulator::Impl::CvodesIntegrator::columns_in_frames(double t) const {
    return columns_ ? columns_->in_frames(t) : std::vector<char>{};
}

void CvodeSimulator::Impl::CvodesIntegrator::flows_with_scale(double t, const double *x, double *f,
                                                              double *f_scale,
                                                              std::size_t *f_terms) {
    if (columns_)
        impl_.restore_nominal_params(columns_->sens());
    if (roots_ == nullptr || !roots_->sliding()) {
        flows_with_scale_as_set(t, x, f, f_scale, f_terms);
        return;
    }
    roots_->slides->flows_with_scale(
        t, x,
        [&](double *f_here, double *scale_here, std::size_t *terms_here) {
            flows_with_scale_as_set(t, x, f_here, scale_here, terms_here);
        },
        f, f_scale, f_terms);
}

// On the branches the model's slots hold.
void CvodeSimulator::Impl::CvodesIntegrator::flows_with_scale_as_set(double t, const double *x,
                                                                     double *f, double *f_scale,
                                                                     std::size_t *f_terms) {
    flux_split_as_stepped(solver_.data, t, x, f, f_scale);
    for (int i = 0; i < n_; ++i) {
        const double af = std::fabs(f[i]);
        if (f_scale[i] > af) {
            f_terms[i] = 2;
        } else {
            f_scale[i] = af;
            f_terms[i] = af > 0.0 ? 1 : 0;
        }
    }
    if (roots_ == nullptr)
        return;
    auto &eval = impl_.model.evaluator();
    for (const auto &fs : roots_->flow_scales) {
        if (fs.species < 0 || fs.species >= n_ || fs.expr_id < 0)
            continue;
        const double s = std::fabs(eval.evaluate(fs.expr_id));
        if (std::isfinite(s) && s > f_scale[fs.species]) {
            f_scale[fs.species] = s;
            if (s > std::fabs(f[fs.species]))
                f_terms[fs.species] = 2;
        }
    }
}

// The right-hand sides read copies of the parameters: a compiled one its own buffer, and a
// run with columns its nominal point (sync_sens_params), which a slot set moves. Every copy
// is set to the model's.
void CvodeSimulator::Impl::CvodesIntegrator::parameters_changed() {
    const auto &params = impl_.model.parameters();
    const auto copy_to = [&](std::vector<double> &out) {
        const std::size_t np = std::min(params.size(), out.size());
        for (std::size_t i = 0; i < np; ++i)
            out[i] = params[i].value;
    };
    if (columns_) {
        SensitivityState &sens = columns_->sens();
        copy_to(sens.p);
        copy_to(sens.p_nominal);
        copy_to(solver_.data.params_nominal_snapshot);
    }
    if (solver_.data.codegen_param_values != nullptr)
        copy_to(solver_.codegen_param_buf);
}

void CvodeSimulator::Impl::CvodesIntegrator::set_restart_limit(double t, const double *x,
                                                               const double *f_limit) {
    restart_limit_.active = true;
    restart_limit_.t = t;
    restart_limit_.x.assign(x, x + n_);
    restart_limit_.f.assign(f_limit, f_limit + n_);
}

void CvodeSimulator::Impl::CvodesIntegrator::take_first_step(double t) {
    std::vector<held::FirstStep> steps = std::exchange(first_steps_, {});
    if (steps.empty())
        return;
    double target = own(t);
    if (columns_ && columns_stop().u > u_now_)
        target = std::min(target, columns_stop().u);
    const auto fits = [&](const held::FirstStep &one) { return u_now_ + one.h < target; };
    steps.erase(steps.begin(), std::find_if(steps.begin(), steps.end(), fits));
    if (steps.empty())
        return;
    // Nothing watches the state on the way, so it is the longest that crosses no root which a much
    // shorter one does not, and the shortest where a condition of the user's may start to hold.
    const auto signs_after = [&](const held::FirstStep &one) {
        std::vector<double> g;
        if (screen_)
            screen_->read_at(u_now_ + one.h, one.x.data(), g);
        std::transform(g.begin(), g.end(), g.begin(),
                       [](double v) { return (v > 0.0) - (v < 0.0); });
        return g;
    };
    const std::vector<double> least = signs_after(steps.back());
    const auto step = std::find_if(steps.begin(), steps.end() - 1, [&](const held::FirstStep &one) {
        return !watch_ && signs_after(one) == least;
    });
    const double u = u_now_ + step->h;
    restart_at(time_of(u), u, step->x.data(), columns_ ? step->s.data() : nullptr);
}

// ─── Restarts ───────────────────────────────────────────────────────────────

// On the state, and the columns, as they stand.
void CvodeSimulator::Impl::CvodesIntegrator::reinit(double t, double u) {
    if (solver_.data.clock.moved() && u > 0.0) {
        soon_ = u * held::kHeldChatterCrossings < u_end_ - u;
        soon_restarts_ += soon_;
    }
    CVodeClearStopTime(solver_.mem);
    if (roots_ != nullptr && roots_->slides != nullptr) {
        roots_->slides->set_up_solver();
        roots_->slides->refuse_a_joint_rate(t, state());
    }
    const int flag = impl_.reinit_cvode(solver_.mem, u, solver_.y, 0.0, t);
    if (flag != CV_SUCCESS)
        throw std::runtime_error("CVodeReInit failed at the held run's restart at t = " +
                                 std::to_string(t) + ": flag " + std::to_string(flag));
    CVodeSetInitStep(solver_.mem, start_.first_step(u));
    solver_.data.clock.restart(t, u);
    u_end_ = solver_.data.clock.own(t_end_);
    restart_guard_clock(solver_.mem, u);
    if (columns_)
        columns_->reinit(t);
    t_restart_ = t;
    stepped_ = false;
}

// reinit(), with every time that is kept on the solver's clock put on the new one, and the watch
// on the steps begins there.
void CvodeSimulator::Impl::CvodesIntegrator::begin_at(double t, double u) {
    reinit(t, u);
    u_now_ -= u;
    for (Goal *goal : {&row_, &stop_})
        goal->u = std::isnan(goal->t) ? goal->u - u : own(goal->t);
    for (Crossings &c : crossings_)
        c.last -= u;
    start_.clock_restarted(u);
    std::copy(state(), state() + n_, x_internal_.begin());
    u_internal_ = 0.0;
    u_scanned_ = 0.0;
    u_watched_ = 0.0;
    u_returned_ = 0.0;
    creep_ = Creep{};
    mid_step_ = false;
    forget_the_step();
    if (columns_)
        columns_->unread();
    if (screen_)
        screen_->start_at(0.0, state());
}

void CvodeSimulator::Impl::CvodesIntegrator::restart(double t, const double *x, const double *s) {
    restart_at(t, own(t), x, s);
}

void CvodeSimulator::Impl::CvodesIntegrator::restart_at(double t, double u, const double *x,
                                                        const double *s) {
    double *y = state();
    if (x != y)
        std::copy(x, x + n_, y);
    pending_.reset();
    restart_limit_.active = false;
    first_steps_.clear();
    solver_.data.nonfinite_witness = {};
    if (columns_) {
        start_.restarted(t, y, s);
        columns_->hand_over(t, y, s);
    }
    begin_at(t, u);
    t_now_ = t;
    u_now_ = 0.0;
    if (columns_)
        columns_->frames().plan_stop(t);
}

// ─── A crossing that needs no restart ───────────────────────────────────────

void CvodeSimulator::Impl::CvodesIntegrator::count_a_crossing(const RootHit &hit, double u) {
    const std::size_t surfaces = roots_->plan->roots.size();
    const std::size_t events = impl_.model.events().size();
    crossings_.resize(surfaces + events + 1, Crossings(own(impl_.run_t_start)));
    Crossings &c =
        crossings_[hit.surface >= 0     ? static_cast<std::size_t>(hit.surface)
                   : hit.event_idx >= 0 ? surfaces + static_cast<std::size_t>(hit.event_idx)
                                        : surfaces + events];
    if (u > c.last) {
        const double gap = u - c.last;
        c.gap_before = ++c.times == 2 ? std::numeric_limits<double>::infinity() : c.gap;
        c.gap = came_back(c, hit, u, gap) ? std::numeric_limits<double>::infinity() : gap;
        c.last = u;
    }
    most_crossed_ = std::max(most_crossed_, ++c.on_step);
}

// Whether the run, which stands on the root `hit` at `u`, came back over it where it had crossed it
// a `gap` before, and stayed within its error of it in between. (Of a comparison that goes round,
// as sin(x) > 0, the next root is another part of the surface, and its partials point the other
// way: it is crossed again however large the error of x is.)
bool CvodeSimulator::Impl::CvodesIntegrator::came_back(Crossings &c, const RootHit &hit, double u,
                                                       double gap) {
    const double t = time_of(u);
    const double *x = state();
    HeldNormal g;
    if (hit.surface >= 0) {
        if (!roots_->plan->roots[static_cast<std::size_t>(hit.surface)].reads_state)
            return false;
        held_eval_root_grad(impl_.model, roots_, hit.surface, t, x, g.species, g.gx, g.gt);
    } else {
        const auto &those = roots_->event_roots;
        const auto root = std::find_if(those.begin(), those.end(), [&](const auto &one) {
            return one.event_idx == hit.event_idx && one.has_residual && one.residual_id >= 0;
        });
        if (hit.event_idx < 0 || root == those.end())
            return false;
        roots_->refresh(impl_.model, t, x);
        const auto k = static_cast<std::size_t>(root - those.begin());
        g = held_read_normal(impl_.model, root->residual_id, root->gt_id,
                             roots_->plan->event_roots[k].gx, root->gx_ids);
    }
    const auto dense = [&](const HeldNormal &of) {
        std::vector<double> v(static_cast<std::size_t>(n_), 0.0);
        for (std::size_t k = 0; k < of.species.size(); ++k)
            v[static_cast<std::size_t>(of.species[k])] = of.gx[k];
        return v;
    };
    const bool same_way = c.normal.species.empty() || g.along(dense(c.normal).data()) > 0.0;
    c.normal = g;
    if (g.species.empty() || !same_way)
        return false;
    std::vector<double> f(static_cast<std::size_t>(n_));
    Integrator::flows(t, x, f.data());
    return held::stayed_within(held_state_tol_g(solver_.tolerances(), x, g.species, g.gx),
                               g.gt + g.along(f.data()), gap);
}

// A root that has not been crossed for some time is not taken to be crossed sooner than after
// that time again.
double CvodeSimulator::Impl::CvodesIntegrator::crossings_in(double length) const {
    double most = 0.0;
    for (const Crossings &c : crossings_) {
        const double shorter = std::min(c.gap, c.gap_before);
        const double longer = std::max(c.gap, c.gap_before);
        const double usual = std::isfinite(longer) ? longer : shorter;
        const double quiet = std::max(1.0, (u_internal_ - c.last) / usual);
        most = std::max(most, length / (shorter * quiet));
    }
    return most;
}

void CvodeSimulator::Impl::CvodesIntegrator::forget_the_step() {
    for (Crossings &c : crossings_)
        c.on_step = 0;
    most_crossed_ = 0;
}

bool CvodeSimulator::Impl::CvodesIntegrator::ends_past(double u) const {
    sunrealtype taken = 0.0;
    sunrealtype next = 0.0;
    CVodeGetLastStep(solver_.mem, &taken);
    CVodeGetCurrentStep(solver_.mem, &next);
    const double h = std::max(std::fabs(taken), std::fabs(next));
    return u_internal_ - u > 2.0 * held::kHeldRootTolUlps * std::numeric_limits<double>::epsilon() *
                                 (std::fabs(u_internal_) + h);
}

// Where the run stands, just past it, at the middle of what is left of the step, and at its end.
// They can differ: a state that turns back to the surface by the end of the step is farthest from
// it on the way, and a burst that begins at the crossing can be over by the middle. One of
// `if(X < thr, 100*exp(-100*(time - t0)), 0)` shows at the crossing, and one of
// `max(0, (time - t0)*exp(-(time - t0)))`, which grows from nothing, just past it.
bool CvodeSimulator::Impl::CvodesIntegrator::flows_ahead(std::vector<double> &f) {
    if (!screen_ || columns_ || !stepped_ || roots_->sliding() || crossed_too_often() ||
        !ends_past(u_now_))
        return false;
    const auto n = static_cast<std::size_t>(n_);
    f.clear();
    for (const double part : {0.5, 1e-7}) {
        const double u = u_now_ + part * (u_internal_ - u_now_);
        const double *x = screen_->state_at(u);
        if (x == nullptr)
            return false;
        f.resize(f.size() + n);
        Integrator::flows(time_of(u), x, f.data() + f.size() - n);
    }
    f.resize(f.size() + 2 * n);
    Integrator::flows(time_of(u_internal_), x_internal_.data(), f.data() + f.size() - 2 * n);
    Integrator::flows(t_now_, state(), f.data() + f.size() - n);
    screen_->read_at(u_internal_, x_internal_.data(), g_ahead_);
    return true;
}

bool CvodeSimulator::Impl::CvodesIntegrator::goes_on_over(const std::vector<double> &before) {
    const std::vector<double> g_before = g_ahead_;
    std::vector<double> now;
    if (!flows_ahead(now))
        return false;
    sunrealtype h = 0.0;
    CVodeGetLastStep(solver_.mem, &h);
    const auto n = static_cast<std::size_t>(n_);
    for (std::size_t k = 0; k < now.size(); ++k) {
        const std::size_t i = k % n;
        const double tolerance = solver_.tolerances().at(i, x_internal_[i]);
        if (!(std::fabs((now[k] - before[k]) * h) <= held::kHeldNoRestart * tolerance))
            return false;
    }
    // CVODES looks for a change of sign from what it read at the end of its step. At a root of its
    // own it is given what the functions are there now (pass_the_root).
    const auto same_sign = [](double a, double b) {
        return (a > 0.0) == (b > 0.0) && (a < 0.0) == (b < 0.0);
    };
    if (!mid_step_ && !std::equal(g_before.begin(), g_before.end(), g_ahead_.begin(), same_sign))
        return false;
    solver_.data.nonfinite_witness = {};
    // The watch on the poles reads the slots where it is primed, and nothing else primes it here.
    if (solver_.data.pole_watch != nullptr)
        solver_.data.pole_watch->primed = false;
    screen_->start_at(u_now_, state());
    return true;
}

// Asked to go on from a root, CVODES reads its functions at that root and at the end of the step.
// It refuses to go on where one is zero just past the root still. Given the values at the end in
// both places it finds nothing between the two, and stands at the end with its history.
bool CvodeSimulator::Impl::CvodesIntegrator::pass_the_root() {
    if (columns_ || roots_->sliding() || crossed_too_often())
        return false;
    screen_->read_at(u_internal_, x_internal_.data(), g_ahead_);
    if (!std::all_of(g_ahead_.begin(), g_ahead_.end(),
                     [](double g) { return std::isfinite(g) && g != 0.0; }))
        return false;
    sunrealtype u_ret = 0.0;
    solver_.data.held_roots_as = &g_ahead_;
    const int flag = CVode(solver_.mem, run_end().u, solver_.y, &u_ret, CV_ONE_STEP);
    solver_.data.held_roots_as = nullptr;
    // It takes a new step instead where the root is the end of the last one to within rounding.
    if (flag != CV_SUCCESS || u_ret != u_internal_)
        return false;
    std::copy(x_internal_.begin(), x_internal_.end(), state());
    screen_->start_at(u_internal_, state());
    mid_step_ = false;
    return true;
}

// The frames' stop at `at`, reached: every frame left, and the columns
// that enter ahead of the next crossing entered, against f here, where
// nothing flips. CVODES restarts on them.
void CvodeSimulator::Impl::CvodesIntegrator::take_columns_stop(const Goal &at) {
    if (at.t == columns_->frames().stop()) {
        sensitivities();
        columns_->hand_over_at_frame_stop(at.t, state());
    } else if (columns_->frames().any()) {
        // The end of an opening, with a column in a frame: every column goes on as it is.
        columns_->hold(at.u);
    } else {
        const double *read = sensitivities();
        std::vector<double> s(read, read + static_cast<std::size_t>(n_) * columns_->count());
        start_.go_on_from_the_end(state(), s);
        columns_->hand_over(time_of(at), state(), s.data());
    }
    begin_at(time_of(at), at.u);
}

CvodeSimulator::Impl::CvodesIntegrator::Goal
CvodeSimulator::Impl::CvodesIntegrator::columns_stop() const {
    const Goal frames = goal_at(columns_->frames().stop());
    const Goal opening = {std::numeric_limits<double>::quiet_NaN(), start_.opening_end()};
    if (!(opening.u > u_now_))
        return frames;
    return frames.u > u_now_ && frames.u <= opening.u ? frames : opening;
}

void CvodeSimulator::Impl::CvodesIntegrator::finish() {
    if (!columns_)
        return;
    sensitivities();
    columns_->leave_frames();
}

bool CvodeSimulator::Impl::CvodesIntegrator::columns_at_rest(double tol) {
    if (!columns_)
        return true;
    if (!stepped_)
        return false;
    const int nc = columns_->count();
    const NVectorArrayGuard rates(N_VCloneVectorArray(nc, solver_.y), nc);
    if (!rates || CVodeGetSensDky(solver_.mem, u_now_, 1, rates.arr) != CV_SUCCESS)
        return false;
    for (int c = 0; c < nc; ++c) {
        const double *rate = N_VGetArrayPointer(rates.arr[c]);
        double sum_sq = 0.0;
        for (int i = 0; i < n_; ++i)
            sum_sq += rate[i] * rate[i];
        if (!(std::sqrt(sum_sq) / static_cast<double>(n_) < tol))
            return false;
    }
    return true;
}

// ─── Advancing ──────────────────────────────────────────────────────────────

AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::advance(double tout, double stop) {
    next_row_ = tout;
    next_instant_ = stop;
    take_first_step(std::min(tout, stop));
    if (single_steps_)
        return step_toward(goal_at(tout), goal_at(std::min(tout, stop)));
    return columns_ ? advance_with_columns(tout, stop) : step_toward(goal_at(tout), goal_at(stop));
}

// A stop the frames asked for on the way is taken first.
AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::advance_with_columns(double tout,
                                                                           double stop) {
    const double target = std::min(tout, stop);
    columns_->unread();
    while (columns_stop().u > u_now_ && columns_stop().u <= own(target)) {
        const Goal at = columns_stop();
        AdvanceResult result = step_toward(at, at);
        if (result.outcome != AdvanceOutcome::Reached)
            return result;
        take_columns_stop(at);
    }
    if (t_now_ < target) {
        if (too_close(target)) {
            // Contract D2 (a), as the loop reaches a row that close to a
            // restart: where the integrator stands.
            refuse_an_output_inside_the_roundoff(impl_.model, t_now_, solver_.y, target,
                                                 solver_.rtol, solver_.atol, solver_.atol_v);
            stand_at(goal_at(target));
        } else {
            // CVODES never steps past a stop of the columns' still ahead: it
            // could not be set on a later call.
            const Goal at = columns_stop();
            AdvanceResult result =
                step_toward(goal_at(tout), at.u > u_now_ && at.u < own(stop) ? at : goal_at(stop));
            if (result.outcome != AdvanceOutcome::Reached)
                return result;
        }
    }
    // The columns in a frame are read on the branches they were
    // integrated on, before the loop flips any.
    if (columns_->frames().any())
        sensitivities();
    return AdvanceResult{};
}

void CvodeSimulator::Impl::CvodesIntegrator::set_stop() {
    const int flag = std::isfinite(stop_.u) ? CVodeSetStopTime(solver_.mem, stop_.u)
                                            : CVodeClearStopTime(solver_.mem);
    if (flag != CV_SUCCESS)
        throw std::runtime_error("CVODES would not take the held run's stop time t = " +
                                 std::to_string(time_of(stop_)) + ": flag " + std::to_string(flag));
}

// CVODES failed on its way to target(). Where a value on one of the branches held is not
// finite, the refusal names that branch (D8).
void CvodeSimulator::Impl::CvodesIntegrator::fail(int flag) {
    CvodeUserData &data = solver_.data;
    if (screen_ && branches_ != nullptr && data.nonfinite_witness.captured &&
        data.starved_species < 0) {
        if (columns_)
            impl_.restore_nominal_params(columns_->sens());
        maybe_refuse_d8_branch(impl_.model, roots_, *branches_, data.nonfinite_witness.t,
                               data.nonfinite_witness.y.data());
    }
    rethrow_pending_callback_error(data);
    start_.refuse_if_unresolved();
    sunrealtype tn = u_now_;
    CVodeGetCurrentTime(solver_.mem, &tn);
    const double at = time_of(static_cast<double>(tn));
    std::string msg = cvode_failure_message(time_of(target()), flag, data, at);
    if (data.clock.moved() && cvode_failure_flag(flag, data) != "pole_crossed") {
        // What SUNDIALS logs of it gives the time on the solver's own clock.
        std::ostringstream where;
        where.precision(17);
        where << " The run stood at t = " << at
              << "; a time in SUNDIALS' own message is counted from t = " << time_of(0.0)
              << ", where the solver last started.";
        msg += where.str();
    }
    throw SolverFailure(msg, cvode_failure_flag(flag, data));
}

// ─── With no roots ──────────────────────────────────────────────────────────

// Issue #1301, as run() refuses it: the staggered sensitivity corrector can hand back an
// output time its step does not span.
void CvodeSimulator::Impl::CvodesIntegrator::refuse_an_output_outside_the_step(double u) const {
    if (inside_last_step(solver_.mem, u))
        return;
    sunrealtype tn = 0.0;
    sunrealtype hu = 0.0;
    CVodeGetCurrentTime(solver_.mem, &tn);
    CVodeGetLastStep(solver_.mem, &hu);
    std::ostringstream msg;
    msg << std::setprecision(17) << "CVODES returned the output time t=" << time_of(u)
        << " from a step [" << time_of(tn - hu) << ", " << time_of(tn)
        << "] that does not span it, so the state there was never read. "
#ifdef BNGSIM_SUNDIALS_CARRIES_1301
        << "This build carries bngsim's fix to the staggered sensitivity corrector, "
           "which should prevent it "
           "(unless BNGSIM_SUNDIALS_STAGGERED_RESTORE=0 turned it off); please "
           "report the model."
#else
        << "This build uses a system SUNDIALS without bngsim's fix to its "
           "staggered sensitivity corrector; build with the fetched "
           "SUNDIALS, or pass sensitivity_method=\"simultaneous\"."
#endif
        ;
    throw std::runtime_error(msg.str());
}

// horizon(), which CVODES sizes its first step for (held_first_step_target). Where its clock has
// started again at 0, its guess of that step follows the distance to the last bit, and every step
// after it follows the guess. Moving a switch time a little would then change the error of the
// whole run, and the difference of two runs would be the difference of their errors (1e-2 of it
// at the default tolerances, for 1e-6). So for that one step it is the power of two below.
//
// A switch that chatters can come back to the same state after the same few steps and never get on
// (S' = 0.1 - E*S^0.12/(K + S^0.12) while S > 0, which rests far below atol). So where this restart
// came so soon after the last that kHeldChatterCrossings stretches as short fit in what is left,
// it is up to 2^7 less, by shares that never repeat: a round of eight fell into step with a pool.
//
// A later step is not given less than the stop: CVODES would go past that.
double CvodeSimulator::Impl::CvodesIntegrator::goal_to_the_horizon() {
    double goal = horizon().u;
    if (first_since_a_restart()) {
        constexpr double golden = 0.6180339887498949;
        goal = std::ldexp(1.0, std::ilogb(goal));
        if (soon_)
            goal *= std::exp2(-7.0 * std::fmod(golden * soon_restarts_, 1.0));
    }
    return held_first_step_target(solver_.mem, impl_.model, solver_.y, target().u, goal,
                                  solver_.rtol, solver_.atol, solver_.atol_v, solver_.data.clock);
}

// target(), but for the first step after a restart.
double CvodeSimulator::Impl::CvodesIntegrator::goal_to_the_target() {
    if (first_since_a_restart())
        return goal_to_the_horizon();
    refuse_a_restart_too_far(solver_.mem, impl_.model, solver_.y, target().u, solver_.rtol,
                             solver_.atol, solver_.atol_v, solver_.data.clock);
    return target().u;
}

// To target() in one call of CVODES, as the previous engine integrates to an output, but for the
// first step after a restart; or step by step while a rung of the columns' error floor lies before
// it, or where the caller is to have each step.
AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::step_to() {
    void *mem = solver_.mem;
    const double target = this->target().u;
    set_stop();
    const bool ladder = columns_ && columns_->ladder_open(t_now_);
    while (true) {
        check_budget();
        if (u_now_ >= target)
            break;
        if (columns_)
            columns_->skip_rungs_to(t_now_);
        const bool rung = ladder && columns_->rung_before(target);
        const bool one_step = single_steps_ || rung || first_since_a_restart();
        const double u_before = u_now_;
        sunrealtype u_ret = 0.0;
        int flag =
            CVode(mem, goal_to_the_target(), solver_.y, &u_ret, one_step ? CV_ONE_STEP : CV_NORMAL);
        if (flag >= 0)
            refuse_a_clock_past_the_doubles(mem); // issue #1838
        retry_while_advancing(mem, target, solver_.y, &u_ret, flag, while_integrating, solver_.data,
                              [this, from = u_now_]() mutable {
                                  check_budget();
                                  sunrealtype end = 0.0;
                                  CVodeGetCurrentTime(solver_.mem, &end);
                                  if (too_short_for_long(from, end, solver_.max_steps))
                                      refuse_a_stall(solver_.mem, while_integrating,
                                                     std::to_string(too_short_) +
                                                         " steps in a row were too short to "
                                                         "move the time, or all of the state",
                                                     solver_.data);
                                  from = static_cast<double>(end);
                              });
        if (columns_ && flag == CV_SUCCESS && u_ret == target)
            refuse_an_output_outside_the_step(u_ret);
        if (flag < 0)
            fail(flag);
        u_now_ = static_cast<double>(u_ret);
        t_now_ = time_of(u_now_);
        stepped_ = true;
        if (single_steps_) {
            if (flag != CV_TSTOP_RETURN && u_now_ < target)
                return AdvanceResult{AdvanceOutcome::Step, {}, 0.0};
            break;
        }
        if (one_step && flag == CV_SUCCESS) {
            if (rung)
                columns_->took_single_step(u_before, u_now_);
            if (u_now_ <= target)
                continue;
            // The step after a stop can outrun the one CVODES reported
            // next: it reports the step it cut to land on the stop. A
            // single step that passes the target leaves the state at its
            // end; the state at the target is read from the step, as
            // CV_NORMAL reads it (the columns are, in sensitivities()).
            if (CVodeGetDky(mem, static_cast<sunrealtype>(target), 0, solver_.y) != CV_SUCCESS)
                throw std::runtime_error(
                    "CVODES could not read the state at t=" + std::to_string(time_of(target)) +
                    " inside the step that passed it");
            break;
        }
        if (u_now_ >= target - 1e-12)
            break;
    }
    stand_at(this->target());
    return AdvanceResult{};
}

// ─── With a watch ───────────────────────────────────────────────────────────

void CvodeSimulator::Impl::CvodesIntegrator::watch(
    std::function<bool(double, const double *)> starts) {
    watch_ = std::move(starts);
    watched_state_ = NVectorGuard(N_VClone(solver_.y));
    if (!watched_state_)
        throw std::runtime_error("Failed to allocate the state a stop condition is asked at");
}

const double *CvodeSimulator::Impl::CvodesIntegrator::state_on_step(double u) {
    if (!(u < u_internal_) ||
        CVodeGetDky(solver_.mem, static_cast<sunrealtype>(u), 0, watched_state_) != CV_SUCCESS)
        return x_internal_.data();
    return N_VGetArrayPointer(watched_state_);
}

bool CvodeSimulator::Impl::CvodesIntegrator::stops_by(double to, double instant) {
    if (!watch_ || !(to > u_watched_))
        return false;
    double before = std::exchange(u_watched_, to);
    sunrealtype tn = 0.0;
    sunrealtype h = 0.0;
    CVodeGetCurrentTime(solver_.mem, &tn);
    CVodeGetLastStep(solver_.mem, &h);
    const auto holds = [&](double u) { return watch_(time_of(u), state_on_step(u)); };
    const double middle = static_cast<double>(tn) - 0.5 * static_cast<double>(h);
    double u = to;
    if (middle > before && middle < to) {
        if (holds(middle))
            u = middle;
        else
            before = middle;
    }
    if (u == to && !holds(to))
        return false;
    for (double half = before + 0.5 * (u - before); half > before && half < u;
         half = before + 0.5 * (u - before))
        (holds(half) ? u : before) = half;
    // One this close before an instant is at that instant, which goes first (contract D18), and
    // a row is asked itself.
    const double tol = held::kHeldRootTolUlps * std::numeric_limits<double>::epsilon() *
                       (std::fabs(static_cast<double>(tn)) + std::fabs(static_cast<double>(h)));
    if (u >= own(next_row_) || u >= instant - tol)
        return false;
    const double *x = state_on_step(u);
    std::copy(x, x + n_, state());
    t_now_ = time_of(u);
    u_now_ = u;
    if (columns_)
        columns_->unread();
    return true;
}

// The solver's own clock tells the shortest of steps from none, but one may be too short for the
// state: 0.5 + 5e-17 is 0.5, so a species that moves at 1 stays where it is, and what it feeds goes
// on as if it stood there. A step is counted as one where it would leave the run's time where it
// was too, and is less than kTooShort of what is left of the run. (One that moves the time is not,
// though a slow species may stay where it is over it: the run gets on.) A few begin many a run,
// and kTooShortInARow end it.
bool CvodeSimulator::Impl::CvodesIntegrator::too_short_for_long(double from, double end,
                                                                int steps) {
    constexpr double kTooShort = 0x1p-40;
    constexpr long long kTooShortInARow = 10000;
    const double h = (end - from) / steps;
    const auto moves_the_time = [&] {
        const double t = time_of(end);
        return t + h != t;
    };
    if (!solver_.data.clock.moved() || h > kTooShort * (run_end().u - end) || moves_the_time()) {
        too_short_ = 0;
        return false;
    }
    too_short_ += steps;
    return too_short_ >= kTooShortInARow;
}

// Whether the clock has only crept for kCreepingSteps in a row, by the rounding of its steps, as
// retry_while_advancing() asks of its batches (#2550). A run that takes its steps one at a time, as
// one with a stop condition does, has no batches, and each step that is rounded up to the next
// double sets standing_still, or too_short_, back to 0. The rounding is that of the run's time,
// which the solver's own is finer than after a restart.
bool CvodeSimulator::Impl::CvodesIntegrator::crept_for_long(double end) {
    if (++creep_.steps < kCreepingSteps / 10)
        return false;
    const double each = (end - creep_.from) / static_cast<double>(creep_.steps);
    const bool crept = only_creeps(each, time_of(end), run_end().u - end);
    creep_ = Creep{end, 0, crept ? creep_.crept + creep_.steps : 0};
    return creep_.crept >= kCreepingSteps;
}

SolverFailure CvodeSimulator::Impl::CvodesIntegrator::stalled(double t, long long steps) {
    return SolverFailure("CVODE stalled at t = " + std::to_string(t) +
                             ": step size collapsed below double precision (t + h == t) for " +
                             std::to_string(steps) + " consecutive steps.",
                         "stalled");
}

void CvodeSimulator::Impl::CvodesIntegrator::count_a_step(bool moved, double end,
                                                          int &standing_still) {
    if (crept_for_long(end))
        refuse_a_stall(solver_.mem, while_integrating,
                       std::to_string(creep_.crept) +
                           " steps in a row advanced the internal time by their rounding alone",
                       solver_.data);
    if (moved) {
        standing_still = 0;
        if (too_short_for_long(u_internal_, end, 1))
            throw stalled(time_of(end), too_short_);
        return;
    }
    start_.refuse_if_unresolved();
    if (++standing_still >= solver_.max_steps)
        throw stalled(time_of(end), standing_still);
}

void CvodeSimulator::Impl::CvodesIntegrator::take_watched_step(int &standing_still) {
    void *mem = solver_.mem;
    sunrealtype u_ret = 0.0;
    const int flag = CVode(mem, goal_to_the_target(), solver_.y, &u_ret, CV_ONE_STEP);
    if (flag >= 0)
        refuse_a_clock_past_the_doubles(mem); // issue #1838
    if (flag < 0)
        fail(flag);
    const double end = static_cast<double>(u_ret);
    count_a_step(end > u_internal_, end, standing_still);
    stepped_ = true;
    u_internal_ = end;
    std::copy(state(), state() + n_, x_internal_.begin());
}

// CV_NORMAL steps until it has passed the target it is given, and CV_ONE_STEP, given the same
// target, takes the same steps. A run with columns climbs the rungs of their error floor's ladder
// at the steps that step_to() climbs them at, those it takes one at a time.
AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::step_to_watched() {
    const double target = this->target().u;
    if (u_now_ >= target)
        return AdvanceResult{};
    set_stop();
    bool climbing = columns_ && columns_->ladder_open(t_now_);
    double at = u_now_;
    int standing_still = 0;
    while (true) {
        check_budget();
        if (columns_)
            columns_->skip_rungs_to(time_of(at));
        climbing = climbing && columns_->rung_before(target);
        if (!(at < u_internal_) || (climbing && u_returned_ == u_internal_)) {
            if (stops_by(u_internal_))
                return stopped();
            take_watched_step(standing_still);
        }
        if (climbing) {
            std::copy(x_internal_.begin(), x_internal_.end(), state());
            columns_->took_single_step(at, u_internal_);
        }
        if (u_internal_ >= target)
            break;
        at = u_internal_;
    }
    sunrealtype h = 0.0;
    CVodeGetLastStep(solver_.mem, &h);
    const double roundoff = 100.0 * std::numeric_limits<double>::epsilon() *
                            (std::fabs(u_internal_) + std::fabs(static_cast<double>(h)));
    u_returned_ = climbing || u_internal_ - target <= roundoff ? u_internal_ : target;
    if (columns_ && target < u_internal_)
        refuse_an_output_outside_the_step(target);
    // CVODES takes a time this close before the stop it stands on for the stop, and gives the
    // state there.
    const double stop = stop_.u;
    return row_at_target(u_internal_ == stop && stop - target <= roundoff ? stop : target);
}

// ─── With roots ─────────────────────────────────────────────────────────────

AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::step_to_rooted() {
    if (pending_) {
        if (past_the_target(pending_->u))
            return row_at_target();
        Root root = std::move(*pending_);
        pending_.reset();
        return stand_on(std::move(root));
    }

    // The last root did not lead to a restart (a touch, or a bounce of one double): what is
    // left of its step is screened on CVODES' interpolant. CVODES would not go on from such
    // a root ("Root found at and very near t") where another function is still zero.
    if (stepped_ && u_scanned_ < u_internal_) {
        sunrealtype h = 0.0;
        CVodeGetLastStep(solver_.mem, &h);
        const double root_tol = held::kHeldRootTolUlps * std::numeric_limits<double>::epsilon() *
                                (std::fabs(u_internal_) + std::fabs(static_cast<double>(h)));
        if (std::optional<Root> root = root_on_the_rest(root_tol))
            return deliver(std::move(*root));
        // The branch was kept at that root, so the flow there leads back to its own side,
        // and yet the rest of the step ends across: the step went over by its own error. It
        // is taken again from the root, or the run would stay on the wrong side, where no
        // step looks for a crossing.
        if (!screen_->went_further_across()) {
            screened_to_the_end();
        } else if (in_the_band(t_now_, target().t) && !moves_by(t_now_, target().t)) {
            stand_at(target());
            if (columns_)
                columns_->unread();
            return AdvanceResult{};
        } else {
            restart(t_now_, state(), sensitivities());
        }
    }
    if (stepped_ && u_internal_ >= target().u)
        return row_at_target();

    // CVODES is given the next stop, or the end of the run, as its target, never an output
    // row on the way: the first step it picks must not depend on the rows (contract G6).
    // That is horizon().
    if (stops_by(u_internal_))
        return stopped();
    if (mid_step_ || crossed_too_often()) {
        if (reached_where_it_stands())
            return AdvanceResult{};
        go_on_from_the_end_of_the_step();
    }
    if (std::exchange(look_at_end_, false) && stepped_)
        look_(time_of(u_internal_), x_internal_.data());
    set_stop();
    const bool ladder = columns_ && columns_->ladder_open(t_now_);
    int standing_still = 0;
    while (true) {
        const Step step = take_step(ladder, standing_still);
        if (std::optional<Root> root = root_on(step))
            return deliver(std::move(*root));
        if (mid_step_) {
            // CVODES stopped at a root that leaves no branch.
            count_a_crossing(RootHit{}, step.u_root);
            if (std::optional<Root> root = root_on_the_rest(step.root_tol))
                return deliver(std::move(*root));
            screened_to_the_end();
            if (step.end >= target().u)
                return row_at_target();
            if (stops_by(step.end))
                return stopped();
            if (reached_where_it_stands())
                return AdvanceResult{};
            go_on_from_the_end_of_the_step();
            set_stop();
        } else if (step.end >= target().u || step.at_stop) {
            look_at_end_ = look_ && !step.at_stop && step.end > target().u;
            return row_at_target();
        } else if (stops_by(step.end)) {
            return stopped();
        } else if (single_steps_) {
            t_now_ = time_of(step.end);
            u_now_ = step.end;
            return AdvanceResult{AdvanceOutcome::Step, {}, 0.0};
        } else if (look_) {
            look_(time_of(step.end), x_internal_.data());
        }
    }
}

// One step of CVODES. `standing_still` counts the steps in a row that have not moved the
// time.
CvodeSimulator::Impl::CvodesIntegrator::Step
CvodeSimulator::Impl::CvodesIntegrator::take_step(bool ladder, int &standing_still) {
    void *mem = solver_.mem;
    check_budget();
    if (columns_)
        columns_->skip_rungs_to(time_of(u_internal_));
    sunrealtype u_ret = 0.0;
    const int flag = CVode(mem, goal_to_the_horizon(), solver_.y, &u_ret, CV_ONE_STEP);
    if (flag >= 0)
        refuse_a_clock_past_the_doubles(mem); // issue #1838
    if (flag < 0)
        fail(flag);
    stepped_ = true;

    sunrealtype tn = 0.0;
    sunrealtype h = 0.0;
    CVodeGetCurrentTime(mem, &tn);
    CVodeGetLastStep(mem, &h);
    Step step;
    step.end = static_cast<double>(tn);
    step.length = std::fabs(static_cast<double>(h));
    step.root_tol = held::kHeldRootTolUlps * std::numeric_limits<double>::epsilon() *
                    (std::fabs(step.end) + step.length);
    step.at_root = flag == CV_ROOT_RETURN;
    step.u_root = static_cast<double>(u_ret);
    step.at_stop = flag == CV_TSTOP_RETURN;

    const bool moved = step.at_root || step.at_stop || step.end > u_internal_;
    if (moved)
        start_.stepped(state());
    count_a_step(moved, step.end, standing_still);

    if (screen_) {
        screen_->expect(crossings_in(step.length));
        forget_the_step();
    }
    u_internal_ = step.end;
    mid_step_ = step.at_root;
    const double *x_end = step.at_root ? screen_->state_at(step.end) : nullptr;
    if (x_end == nullptr)
        x_end = state();
    std::copy(x_end, x_end + n_, x_internal_.begin());
    if (ladder && !step.at_root)
        columns_->climb_to(time_of(step.end));
    return step;
}

// The first root on a step, CVODES' own or the screen's. Where there is none, the step
// counts as screened: to its end, or to CVODES' root where that leaves no branch.
std::optional<CvodeSimulator::Impl::CvodesIntegrator::Root>
CvodeSimulator::Impl::CvodesIntegrator::root_on(const Step &step) {
    const double from = std::max(u_scanned_, step.end - step.length);
    const double to = step.at_root ? step.u_root : step.end;
    screen_->end_at(to, step.at_root ? state() : x_internal_.data());
    HeldStepScreen::Found screened;
    if (to > from)
        screened = screen_->screen(from, to, step.root_tol, /*with_end=*/false);
    std::vector<RootHit> hits;
    if (step.at_root)
        hits = screen_->cvodes_roots(step.end, x_internal_.data());
    if (screened.any() && (hits.empty() || screened.t < to - step.root_tol))
        return root_at(screened.t, std::move(screened.hits), step.root_tol, nullptr);
    if (!hits.empty()) {
        screen_->add_coincident(hits, screened, to, step.end, step.root_tol);
        const double u = screen_->exact_time(from, to, step.root_tol);
        return root_at(u, std::move(hits), step.root_tol, u < to ? nullptr : state());
    }
    const double *x = step.at_root ? state() : x_internal_.data();
    screened_to(to);
    if (roots_->sliding())
        roots_->slides->refuse_a_joint_rate(time_of(to), x);
    return std::nullopt;
}

// The first root on what is left of CVODES' last step.
std::optional<CvodeSimulator::Impl::CvodesIntegrator::Root>
CvodeSimulator::Impl::CvodesIntegrator::root_on_the_rest(double root_tol) {
    // The events there may have settled a trigger since the start was read.
    if (roots_->any_beside_a_surface())
        screen_->start_at(u_now_, state());
    screen_->end_at(u_internal_, x_internal_.data());
    HeldStepScreen::Found found =
        screen_->screen(u_scanned_, u_internal_, root_tol, /*with_end=*/true);
    if (found.any())
        return root_at(found.t, std::move(found.hits), root_tol, nullptr);
    return std::nullopt;
}

void CvodeSimulator::Impl::CvodesIntegrator::screened_to_the_end() { screened_to(u_internal_); }

// No step follows one that goes past the run's end, and the run ends before it: a trigger that is
// on its threshold there still is so for the next run.
void CvodeSimulator::Impl::CvodesIntegrator::screened_to(double u) {
    if (u <= run_end().u)
        screen_->move_on();
    u_scanned_ = u;
}

// The root at `u` on the last step, where the state is `x` (null: read it there).
CvodeSimulator::Impl::CvodesIntegrator::Root
CvodeSimulator::Impl::CvodesIntegrator::root_at(double u, std::vector<RootHit> hits,
                                                double root_tol, const double *x) {
    if (x == nullptr)
        x = screen_->state_at(u);
    if (x == nullptr)
        x = x_internal_.data();
    Root root;
    root.u = u;
    root.root_tol = root_tol;
    root.x.assign(x, x + n_); // before the screen reads another state into `x`
    screen_->mark_leaps(hits, u_scanned_, u, root_tol);
    root.hits = std::move(hits);
    if (columns_)
        columns_->read_on_step(u, root.x.data(), root.s);
    return root;
}

AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::deliver(Root root) {
    if (!past_the_target(root.u))
        return stand_on(std::move(root));
    pending_ = std::move(root);
    return row_at_target();
}

AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::stand_on(Root root) {
    if (stops_by(root.u, root.u))
        return stopped();
    std::copy(root.x.begin(), root.x.end(), state());
    if (columns_)
        columns_->take(root.u, std::move(root.s));
    for (const RootHit &hit : root.hits)
        count_a_crossing(hit, root.u);
    t_now_ = time_of(root.u);
    u_now_ = root.u;
    u_scanned_ = root.u;
    screen_->start_at(root.u, state());
    // The loop places the root among the run's times, and it is known there to no less than two of
    // them that are side by side.
    const double beside = std::nextafter(t_now_, std::numeric_limits<double>::infinity()) - t_now_;
    return AdvanceResult{AdvanceOutcome::Root, std::move(root.hits),
                         std::max(root.root_tol, 2.0 * beside)};
}

AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::row_at_target(double read_at) {
    if (stops_by(target().u))
        return stopped();
    if (!(read_at < u_internal_) ||
        CVodeGetDky(solver_.mem, static_cast<sunrealtype>(read_at), 0, solver_.y) != CV_SUCCESS)
        std::copy(x_internal_.begin(), x_internal_.end(), state());
    stand_at(target());
    if (columns_)
        columns_->unread();
    return AdvanceResult{};
}

// CVODES stopped at a root inside its last step, and the run goes on past it with no restart of
// the loop's. CVODES would not go on from the root itself where another function is zero beside it
// (see step_to_rooted): it is taken to the end of that step first. Where that cannot be, it is
// restarted there, the columns in the frames they are in.
void CvodeSimulator::Impl::CvodesIntegrator::go_on_from_the_end_of_the_step() {
    if (pass_the_root())
        return;
    std::copy(x_internal_.begin(), x_internal_.end(), state());
    if (columns_)
        columns_->hold(u_internal_);
    begin_at(time_of(u_internal_), u_internal_);
}

// Whether horizon(), the next stop or the end of the run, is so close to the
// end of the step just taken that it is reached there, with no step from a
// restart at that end (contract D2 (a), as too_close() after a restart).
// target(), no later, is then taken as reached with the state there.
// CVODE is left as it is: the next advance() restarts it.
bool CvodeSimulator::Impl::CvodesIntegrator::reached_where_it_stands() {
    const double t = time_of(u_internal_);
    if (!in_the_band(t, horizon().t))
        return false;
    std::copy(x_internal_.begin(), x_internal_.end(), state());
    if (moves_by(t, horizon().t))
        return false;
    if (columns_) {
        std::vector<double> s;
        columns_->read_on_step(u_internal_, x_internal_.data(), s);
        columns_->take(target().u, std::move(s));
    }
    stand_at(target());
    return true;
}

} // namespace bngsim
