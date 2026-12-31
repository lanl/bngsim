// CVODES behind the held loop (held_integrator.hpp).

#include "held_integrator.hpp"

#include "held_engine.hpp"
#include "held_guard.hpp"
#include "held_slides.hpp"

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

CvodeSimulator::Impl::CvodesIntegrator::CvodesIntegrator(Impl &impl, const HeldSolver &solver,
                                                         WallClockBudget &budget, double t0,
                                                         double t_end, HeldRootRuntime *roots,
                                                         const std::vector<double> *branches,
                                                         std::unique_ptr<HeldColumns> columns)
    : impl_(impl), solver_(solver), budget_(budget), n_(impl.model.n_species()), t_end_(t_end),
      roots_(roots), branches_(branches), columns_(std::move(columns)),
      start_(restart_limit_, solver.data, n_, columns_ ? columns_->count() : 0), t_now_(t0),
      t_restart_(t0), t_scanned_(t0), t_internal_(t0), x_internal_(state(), state() + n_),
      t_watched_(t0), t_returned_(t0) {
    if (roots_ != nullptr && roots_->n_cvode_roots > 0) {
        screen_.emplace(impl_, solver_, *roots_, columns_ ? &columns_->sens() : nullptr, t0, t_end);
        screen_->start_at(t0, state());
    }
    if (columns_)
        columns_->frames().plan_stop(t0);
}

// ─── The run's state and right-hand side, as the loop asks for them ─────────

// Read once a time, at the end of advance(), before the loop flips a slot there.
const double *CvodeSimulator::Impl::CvodesIntegrator::sensitivities() {
    if (!columns_)
        return nullptr;
    return stepped_ ? columns_->read(t_now_, state()) : columns_->data();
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

void CvodeSimulator::Impl::CvodesIntegrator::take_first_step(double target) {
    std::vector<held::FirstStep> steps = std::exchange(first_steps_, {});
    if (columns_ && columns_stop() > t_now_)
        target = std::min(target, columns_stop());
    const auto fits = [&](const held::FirstStep &one) { return t_now_ + one.h < target; };
    steps.erase(steps.begin(), std::find_if(steps.begin(), steps.end(), fits));
    if (steps.empty())
        return;
    // Nothing watches the state on the way, so it is the longest that crosses no root which a much
    // shorter one does not, and the shortest where a condition of the user's may start to hold.
    const auto signs_after = [&](const held::FirstStep &one) {
        std::vector<double> g;
        if (screen_)
            screen_->read_at(t_now_ + one.h, one.x.data(), g);
        std::transform(g.begin(), g.end(), g.begin(),
                       [](double v) { return (v > 0.0) - (v < 0.0); });
        return g;
    };
    const std::vector<double> least = signs_after(steps.back());
    const auto step = std::find_if(steps.begin(), steps.end() - 1, [&](const held::FirstStep &one) {
        return !watch_ && signs_after(one) == least;
    });
    restart(t_now_ + step->h, step->x.data(), columns_ ? step->s.data() : nullptr);
}

// ─── Restarts ───────────────────────────────────────────────────────────────

// CVODES restarted at `t` on the state, and the columns, as they stand.
void CvodeSimulator::Impl::CvodesIntegrator::reinit(double t) {
    CVodeClearStopTime(solver_.mem);
    if (roots_ != nullptr && roots_->slides != nullptr) {
        roots_->slides->set_up_solver();
        roots_->slides->refuse_a_joint_rate(t, state());
    }
    const int flag = impl_.reinit_cvode(solver_.mem, t, solver_.y);
    if (flag != CV_SUCCESS)
        throw std::runtime_error("CVodeReInit failed at the held run's restart at t = " +
                                 std::to_string(t) + ": flag " + std::to_string(flag));
    if (columns_)
        columns_->reinit(t);
    t_restart_ = t;
    stepped_ = false;
}

// reinit(), and the watch on the steps begins at `t`.
void CvodeSimulator::Impl::CvodesIntegrator::begin_at(double t) {
    reinit(t);
    std::copy(state(), state() + n_, x_internal_.begin());
    t_internal_ = t;
    t_scanned_ = t;
    t_watched_ = t;
    t_returned_ = t;
    mid_step_ = false;
    forget_the_step();
    if (columns_)
        columns_->unread();
    if (screen_)
        screen_->start_at(t, state());
}

void CvodeSimulator::Impl::CvodesIntegrator::restart(double t, const double *x, const double *s) {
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
    begin_at(t);
    t_now_ = t;
    if (columns_)
        columns_->frames().plan_stop(t);
}

// ─── A crossing that needs no restart ───────────────────────────────────────

void CvodeSimulator::Impl::CvodesIntegrator::count_a_crossing(const RootHit &hit, double t) {
    const std::size_t surfaces = roots_->plan->roots.size();
    const std::size_t events = impl_.model.events().size();
    crossings_.resize(surfaces + events + 1, Crossings(impl_.run_t_start));
    Crossings &c =
        crossings_[hit.surface >= 0     ? static_cast<std::size_t>(hit.surface)
                   : hit.event_idx >= 0 ? surfaces + static_cast<std::size_t>(hit.event_idx)
                                        : surfaces + events];
    if (t > c.last) {
        const double gap = t - c.last;
        c.gap_before = ++c.times == 2 ? std::numeric_limits<double>::infinity() : c.gap;
        c.gap = came_back(c, hit, t, gap) ? std::numeric_limits<double>::infinity() : gap;
        c.last = t;
    }
    most_crossed_ = std::max(most_crossed_, ++c.on_step);
}

// Whether the run, which stands on the root `hit` at `t`, came back over it where it had crossed it
// a `gap` before, and stayed within its error of it in between. (Of a comparison that goes round,
// as sin(x) > 0, the next root is another part of the surface, and its partials point the other
// way: it is crossed again however large the error of x is.)
bool CvodeSimulator::Impl::CvodesIntegrator::came_back(Crossings &c, const RootHit &hit, double t,
                                                       double gap) {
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
        const double quiet = std::max(1.0, (t_internal_ - c.last) / usual);
        most = std::max(most, length / (shorter * quiet));
    }
    return most;
}

void CvodeSimulator::Impl::CvodesIntegrator::forget_the_step() {
    for (Crossings &c : crossings_)
        c.on_step = 0;
    most_crossed_ = 0;
}

bool CvodeSimulator::Impl::CvodesIntegrator::ends_past(double t) const {
    sunrealtype taken = 0.0;
    sunrealtype next = 0.0;
    CVodeGetLastStep(solver_.mem, &taken);
    CVodeGetCurrentStep(solver_.mem, &next);
    const double h = std::max(std::fabs(taken), std::fabs(next));
    return t_internal_ - t > 2.0 * held::kHeldRootTolUlps * std::numeric_limits<double>::epsilon() *
                                 (std::fabs(t_internal_) + h);
}

// Where the run stands, just past it, at the middle of what is left of the step, and at its end.
// They can differ: a state that turns back to the surface by the end of the step is farthest from
// it on the way, and a burst that begins at the crossing can be over by the middle. One of
// `if(X < thr, 100*exp(-100*(time - t0)), 0)` shows at the crossing, and one of
// `max(0, (time - t0)*exp(-(time - t0)))`, which grows from nothing, just past it.
bool CvodeSimulator::Impl::CvodesIntegrator::flows_ahead(std::vector<double> &f) {
    if (!screen_ || columns_ || !stepped_ || roots_->sliding() || crossed_too_often() ||
        !ends_past(t_now_))
        return false;
    const auto n = static_cast<std::size_t>(n_);
    f.clear();
    for (const double part : {0.5, 1e-7}) {
        const double t = t_now_ + part * (t_internal_ - t_now_);
        const double *x = screen_->state_at(t);
        if (x == nullptr)
            return false;
        f.resize(f.size() + n);
        Integrator::flows(t, x, f.data() + f.size() - n);
    }
    f.resize(f.size() + 2 * n);
    Integrator::flows(t_internal_, x_internal_.data(), f.data() + f.size() - 2 * n);
    Integrator::flows(t_now_, state(), f.data() + f.size() - n);
    screen_->read_at(t_internal_, x_internal_.data(), g_ahead_);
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
    screen_->start_at(t_now_, state());
    return true;
}

// Asked to go on from a root, CVODES reads its functions at that root and at the end of the step.
// It refuses to go on where one is zero just past the root still. Given the values at the end in
// both places it finds nothing between the two, and stands at the end with its history.
bool CvodeSimulator::Impl::CvodesIntegrator::pass_the_root() {
    if (columns_ || roots_->sliding() || crossed_too_often())
        return false;
    screen_->read_at(t_internal_, x_internal_.data(), g_ahead_);
    if (!std::all_of(g_ahead_.begin(), g_ahead_.end(),
                     [](double g) { return std::isfinite(g) && g != 0.0; }))
        return false;
    sunrealtype t_ret = 0.0;
    solver_.data.held_roots_as = &g_ahead_;
    const int flag = CVode(solver_.mem, t_end_, solver_.y, &t_ret, CV_ONE_STEP);
    solver_.data.held_roots_as = nullptr;
    // It takes a new step instead where the root is the end of the last one to within rounding.
    if (flag != CV_SUCCESS || t_ret != t_internal_)
        return false;
    std::copy(x_internal_.begin(), x_internal_.end(), state());
    screen_->start_at(t_internal_, state());
    mid_step_ = false;
    return true;
}

// The frames' stop at `at`, reached: every frame left, and the columns
// that enter ahead of the next crossing entered, against f here, where
// nothing flips. CVODES restarts on them.
void CvodeSimulator::Impl::CvodesIntegrator::take_columns_stop(double at) {
    if (at == columns_->frames().stop()) {
        sensitivities();
        columns_->hand_over_at_frame_stop(at, state());
    } else if (columns_->frames().any()) {
        // The end of an opening, with a column in a frame: every column goes on as it is.
        columns_->hold(at);
    } else {
        const double *read = sensitivities();
        std::vector<double> s(read, read + static_cast<std::size_t>(n_) * columns_->count());
        start_.go_on_from_the_end(state(), s);
        columns_->hand_over(at, state(), s.data());
    }
    begin_at(at);
}

double CvodeSimulator::Impl::CvodesIntegrator::columns_stop() const {
    const double frames = columns_->frames().stop();
    const double opening = start_.opening_end();
    if (!(opening > t_now_))
        return frames;
    return frames > t_now_ ? std::min(frames, opening) : opening;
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
    if (!rates || CVodeGetSensDky(solver_.mem, t_now_, 1, rates.arr) != CV_SUCCESS)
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
        return step_toward(tout, std::min(tout, stop));
    return columns_ ? advance_with_columns(tout, stop) : step_toward(tout, stop);
}

// A stop the frames asked for on the way is taken first.
AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::advance_with_columns(double tout,
                                                                           double stop) {
    const double target = std::min(tout, stop);
    columns_->unread();
    while (columns_stop() > t_now_ && columns_stop() <= target) {
        const double at = columns_stop();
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
            t_now_ = target;
        } else {
            // CVODES never steps past a stop of the columns' still ahead: it
            // could not be set on a later call.
            const double at = columns_stop();
            AdvanceResult result = step_toward(tout, at > t_now_ && at < stop ? at : stop);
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

void CvodeSimulator::Impl::CvodesIntegrator::set_stop(double stop) {
    const int flag =
        std::isfinite(stop) ? CVodeSetStopTime(solver_.mem, stop) : CVodeClearStopTime(solver_.mem);
    if (flag != CV_SUCCESS)
        throw std::runtime_error("CVODES would not take the held run's stop time t = " +
                                 std::to_string(stop) + ": flag " + std::to_string(flag));
}

// CVODES failed on its way to `target`. Where a value on one of the branches held is not
// finite, the refusal names that branch (D8).
void CvodeSimulator::Impl::CvodesIntegrator::fail(int flag, double target) {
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
    sunrealtype t_internal = t_now_;
    CVodeGetCurrentTime(solver_.mem, &t_internal);
    throw SolverFailure(cvode_failure_message(target, flag, data, static_cast<double>(t_internal)),
                        cvode_failure_flag(flag, data));
}

// ─── With no roots ──────────────────────────────────────────────────────────

// Issue #1301, as run() refuses it: the staggered sensitivity corrector can hand back an
// output time its step does not span.
void CvodeSimulator::Impl::CvodesIntegrator::refuse_an_output_outside_the_step(double t) const {
    if (inside_last_step(solver_.mem, t))
        return;
    sunrealtype tn = 0.0;
    sunrealtype hu = 0.0;
    CVodeGetCurrentTime(solver_.mem, &tn);
    CVodeGetLastStep(solver_.mem, &hu);
    std::ostringstream msg;
    msg << std::setprecision(17) << "CVODES returned the output time t=" << t << " from a step ["
        << (tn - hu) << ", " << tn << "] that does not span it, so the state there was never read. "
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

// To min(tout, stop) in one call of CVODES, as the previous engine integrates to an output; or
// step by step while a rung of the columns' error floor lies before it, or where the caller
// is to have each step.
AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::step_to(double tout, double stop) {
    void *mem = solver_.mem;
    const double target = std::min(tout, stop);
    set_stop(stop);
    const bool ladder = columns_ && columns_->ladder_open(t_now_);
    while (true) {
        check_budget();
        if (t_now_ >= target)
            break;
        if (columns_)
            columns_->skip_rungs_to(t_now_);
        const bool one_step = single_steps_ || (ladder && columns_->rung_before(target));
        const double t_before = t_now_;
        refuse_a_restart_too_far(mem, impl_.model, solver_.y, target, solver_.rtol, solver_.atol,
                                 solver_.atol_v);
        sunrealtype t_ret = 0.0;
        int flag = CVode(mem, target, solver_.y, &t_ret, one_step ? CV_ONE_STEP : CV_NORMAL);
        if (flag >= 0)
            refuse_a_clock_past_the_doubles(mem); // issue #1838
        retry_while_advancing(mem, target, solver_.y, &t_ret, flag,
                              "while integrating to the next output point or stop", solver_.data,
                              [this] { check_budget(); });
        if (columns_ && flag == CV_SUCCESS && t_ret == target)
            refuse_an_output_outside_the_step(t_ret);
        if (flag < 0)
            fail(flag, target);
        t_now_ = static_cast<double>(t_ret);
        stepped_ = true;
        if (single_steps_) {
            if (flag != CV_TSTOP_RETURN && t_now_ < target)
                return AdvanceResult{AdvanceOutcome::Step, {}, 0.0};
            break;
        }
        if (one_step && flag == CV_SUCCESS) {
            columns_->took_single_step(t_before, t_now_);
            if (t_now_ <= target)
                continue;
            // The step after a stop can outrun the one CVODES reported
            // next: it reports the step it cut to land on the stop. A
            // single step that passes the target leaves the state at its
            // end; the state at the target is read from the step, as
            // CV_NORMAL reads it (the columns are, in sensitivities()).
            if (CVodeGetDky(mem, static_cast<sunrealtype>(target), 0, solver_.y) != CV_SUCCESS)
                throw std::runtime_error(
                    "CVODES could not read the state at t=" + std::to_string(target) +
                    " inside the step that passed it");
            break;
        }
        if (t_now_ >= target - 1e-12)
            break;
    }
    t_now_ = target;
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

const double *CvodeSimulator::Impl::CvodesIntegrator::state_on_step(double t) {
    if (!(t < t_internal_) ||
        CVodeGetDky(solver_.mem, static_cast<sunrealtype>(t), 0, watched_state_) != CV_SUCCESS)
        return x_internal_.data();
    return N_VGetArrayPointer(watched_state_);
}

bool CvodeSimulator::Impl::CvodesIntegrator::stops_by(double to, double instant) {
    if (!watch_ || !(to > t_watched_))
        return false;
    double before = std::exchange(t_watched_, to);
    sunrealtype tn = 0.0;
    sunrealtype h = 0.0;
    CVodeGetCurrentTime(solver_.mem, &tn);
    CVodeGetLastStep(solver_.mem, &h);
    const auto holds = [&](double t) { return watch_(t, state_on_step(t)); };
    const double middle = static_cast<double>(tn) - 0.5 * static_cast<double>(h);
    double t = to;
    if (middle > before && middle < to) {
        if (holds(middle))
            t = middle;
        else
            before = middle;
    }
    if (t == to && !holds(to))
        return false;
    for (double half = before + 0.5 * (t - before); half > before && half < t;
         half = before + 0.5 * (t - before))
        (holds(half) ? t : before) = half;
    // One this close before an instant is at that instant, which goes first (contract D18), and
    // a row is asked itself.
    const double tol = held::kHeldRootTolUlps * std::numeric_limits<double>::epsilon() *
                       (std::fabs(static_cast<double>(tn)) + std::fabs(static_cast<double>(h)));
    if (t >= next_row_ || t >= instant - tol)
        return false;
    const double *x = state_on_step(t);
    std::copy(x, x + n_, state());
    t_now_ = t;
    if (columns_)
        columns_->unread();
    return true;
}

void CvodeSimulator::Impl::CvodesIntegrator::count_a_step(bool moved, double end,
                                                          int &standing_still) {
    if (moved) {
        standing_still = 0;
        return;
    }
    start_.refuse_if_unresolved();
    if (++standing_still >= solver_.max_steps)
        throw SolverFailure("CVODE stalled at t = " + std::to_string(end) +
                                ": step size collapsed below double precision (t + h == t) for " +
                                std::to_string(standing_still) + " consecutive steps.",
                            "stalled");
}

void CvodeSimulator::Impl::CvodesIntegrator::take_watched_step(double target, int &standing_still) {
    void *mem = solver_.mem;
    refuse_a_restart_too_far(mem, impl_.model, solver_.y, target, solver_.rtol, solver_.atol,
                             solver_.atol_v);
    sunrealtype t_ret = 0.0;
    const int flag = CVode(mem, target, solver_.y, &t_ret, CV_ONE_STEP);
    if (flag >= 0)
        refuse_a_clock_past_the_doubles(mem); // issue #1838
    if (flag < 0)
        fail(flag, target);
    const double end = static_cast<double>(t_ret);
    count_a_step(end > t_internal_, end, standing_still);
    stepped_ = true;
    t_internal_ = end;
    std::copy(state(), state() + n_, x_internal_.begin());
}

// CV_NORMAL steps until it has passed the target it is given, and CV_ONE_STEP, given the same
// target, takes the same steps. A run with columns climbs the rungs of their error floor's ladder
// at the steps that step_to() climbs them at, those it takes one at a time.
AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::step_to_watched(double tout, double stop) {
    const double target = std::min(tout, stop);
    if (t_now_ >= target)
        return AdvanceResult{};
    set_stop(stop);
    bool climbing = columns_ && columns_->ladder_open(t_now_);
    double at = t_now_;
    int standing_still = 0;
    while (true) {
        check_budget();
        if (columns_)
            columns_->skip_rungs_to(at);
        climbing = climbing && columns_->rung_before(target);
        if (!(at < t_internal_) || (climbing && t_returned_ == t_internal_)) {
            if (stops_by(t_internal_))
                return stopped();
            take_watched_step(target, standing_still);
        }
        if (climbing) {
            std::copy(x_internal_.begin(), x_internal_.end(), state());
            columns_->took_single_step(at, t_internal_);
        }
        if (t_internal_ >= target)
            break;
        at = t_internal_;
    }
    sunrealtype h = 0.0;
    CVodeGetLastStep(solver_.mem, &h);
    const double roundoff = 100.0 * std::numeric_limits<double>::epsilon() *
                            (std::fabs(t_internal_) + std::fabs(static_cast<double>(h)));
    t_returned_ = climbing || t_internal_ - target <= roundoff ? t_internal_ : target;
    if (columns_ && target < t_internal_)
        refuse_an_output_outside_the_step(target);
    // CVODES takes a time this close before the stop it stands on for the stop, and gives the
    // state there.
    return row_at(target, t_internal_ == stop && stop - target <= roundoff ? stop : target);
}

// ─── With roots ─────────────────────────────────────────────────────────────

AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::step_to_rooted(double tout, double stop) {
    const double target = std::min(tout, stop);
    if (pending_) {
        if (pending_->t > target)
            return row_at(target);
        Root root = std::move(*pending_);
        pending_.reset();
        return stand_on(std::move(root));
    }

    // The last root did not lead to a restart (a touch, or a bounce of one double): what is
    // left of its step is screened on CVODES' interpolant. CVODES would not go on from such
    // a root ("Root found at and very near t") where another function is still zero.
    if (stepped_ && t_scanned_ < t_internal_) {
        sunrealtype h = 0.0;
        CVodeGetLastStep(solver_.mem, &h);
        const double root_tol = held::kHeldRootTolUlps * std::numeric_limits<double>::epsilon() *
                                (std::fabs(t_internal_) + std::fabs(static_cast<double>(h)));
        if (std::optional<Root> root = root_on_the_rest(root_tol))
            return deliver(std::move(*root), target);
        // The branch was kept at that root, so the flow there leads back to its own side,
        // and yet the rest of the step ends across: the step went over by its own error. It
        // is taken again from the root, or the run would stay on the wrong side, where no
        // step looks for a crossing.
        if (!screen_->went_further_across()) {
            screened_to_the_end();
        } else if (target - t_now_ < near_output(t_now_, target)) {
            t_now_ = target;
            if (columns_)
                columns_->unread();
            return AdvanceResult{};
        } else {
            restart(t_now_, state(), sensitivities());
        }
    }
    if (stepped_ && t_internal_ >= target)
        return row_at(target);

    // CVODES is given the next stop, or the end of the run, as its target, never an output
    // row on the way: the first step it picks must not depend on the rows (contract G6).
    const double horizon = std::max(target, std::isfinite(stop) ? stop : t_end_);
    if (stops_by(t_internal_))
        return stopped();
    if (mid_step_ || crossed_too_often()) {
        if (reached_where_it_stands(target, horizon))
            return AdvanceResult{};
        go_on_from_the_end_of_the_step();
    }
    set_stop(stop);
    const bool ladder = columns_ && columns_->ladder_open(t_now_);
    int standing_still = 0;
    while (true) {
        const Step step = take_step(target, horizon, ladder, standing_still);
        if (std::optional<Root> root = root_on(step))
            return deliver(std::move(*root), target);
        if (mid_step_) {
            // CVODES stopped at a root that leaves no branch.
            count_a_crossing(RootHit{}, step.t_root);
            if (std::optional<Root> root = root_on_the_rest(step.root_tol))
                return deliver(std::move(*root), target);
            screened_to_the_end();
            if (step.end >= target)
                return row_at(target);
            if (stops_by(step.end))
                return stopped();
            if (reached_where_it_stands(target, horizon))
                return AdvanceResult{};
            go_on_from_the_end_of_the_step();
            set_stop(stop);
        } else if (step.end >= target || step.at_stop) {
            return row_at(target);
        } else if (stops_by(step.end)) {
            return stopped();
        } else if (single_steps_) {
            t_now_ = step.end;
            return AdvanceResult{AdvanceOutcome::Step, {}, 0.0};
        }
    }
}

// One step of CVODES. `standing_still` counts the steps in a row that have not moved the
// time.
CvodeSimulator::Impl::CvodesIntegrator::Step
CvodeSimulator::Impl::CvodesIntegrator::take_step(double target, double horizon, bool ladder,
                                                  int &standing_still) {
    void *mem = solver_.mem;
    check_budget();
    if (columns_)
        columns_->skip_rungs_to(t_internal_);
    const double first_tout = held_first_step_target(mem, impl_.model, solver_.y, target, horizon,
                                                     solver_.rtol, solver_.atol, solver_.atol_v);
    sunrealtype t_ret = 0.0;
    const int flag = CVode(mem, first_tout, solver_.y, &t_ret, CV_ONE_STEP);
    if (flag >= 0)
        refuse_a_clock_past_the_doubles(mem); // issue #1838
    if (flag < 0)
        fail(flag, target);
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
    step.t_root = static_cast<double>(t_ret);
    step.at_stop = flag == CV_TSTOP_RETURN;

    const bool moved = step.at_root || step.at_stop || step.end > t_internal_;
    if (moved)
        start_.stepped(state());
    count_a_step(moved, step.end, standing_still);

    if (screen_) {
        screen_->expect(crossings_in(step.length));
        forget_the_step();
    }
    t_internal_ = step.end;
    mid_step_ = step.at_root;
    const double *x_end = step.at_root ? screen_->state_at(step.end) : nullptr;
    if (x_end == nullptr)
        x_end = state();
    std::copy(x_end, x_end + n_, x_internal_.begin());
    if (ladder && !step.at_root)
        columns_->climb_to(step.end);
    return step;
}

// The first root on a step, CVODES' own or the screen's. Where there is none, the step
// counts as screened: to its end, or to CVODES' root where that leaves no branch.
std::optional<CvodeSimulator::Impl::CvodesIntegrator::Root>
CvodeSimulator::Impl::CvodesIntegrator::root_on(const Step &step) {
    const double from = std::max(t_scanned_, std::max(t_restart_, step.end - step.length));
    const double to = step.at_root ? step.t_root : step.end;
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
        const double t = screen_->exact_time(from, to, step.root_tol);
        return root_at(t, std::move(hits), step.root_tol, t < to ? nullptr : state());
    }
    const double *x = step.at_root ? state() : x_internal_.data();
    screened_to(to);
    if (roots_->sliding())
        roots_->slides->refuse_a_joint_rate(to, x);
    return std::nullopt;
}

// The first root on what is left of CVODES' last step.
std::optional<CvodeSimulator::Impl::CvodesIntegrator::Root>
CvodeSimulator::Impl::CvodesIntegrator::root_on_the_rest(double root_tol) {
    // The events there may have settled a trigger since the start was read.
    if (roots_->any_beside_a_surface())
        screen_->start_at(t_now_, state());
    screen_->end_at(t_internal_, x_internal_.data());
    HeldStepScreen::Found found =
        screen_->screen(t_scanned_, t_internal_, root_tol, /*with_end=*/true);
    if (found.any())
        return root_at(found.t, std::move(found.hits), root_tol, nullptr);
    return std::nullopt;
}

void CvodeSimulator::Impl::CvodesIntegrator::screened_to_the_end() { screened_to(t_internal_); }

// No step follows one that goes past the run's end, and the run ends before it: a trigger that is
// on its threshold there still is so for the next run.
void CvodeSimulator::Impl::CvodesIntegrator::screened_to(double t) {
    if (t <= t_end_)
        screen_->move_on();
    t_scanned_ = t;
}

// The root at `t` on the last step, where the state is `x` (null: read it there).
CvodeSimulator::Impl::CvodesIntegrator::Root
CvodeSimulator::Impl::CvodesIntegrator::root_at(double t, std::vector<RootHit> hits,
                                                double root_tol, const double *x) {
    if (x == nullptr)
        x = screen_->state_at(t);
    if (x == nullptr)
        x = x_internal_.data();
    Root root;
    root.t = t;
    root.root_tol = root_tol;
    root.x.assign(x, x + n_); // before the screen reads another state into `x`
    screen_->mark_leaps(hits, std::max(t_scanned_, t_restart_), t, root_tol);
    root.hits = std::move(hits);
    if (columns_)
        columns_->read_on_step(t, root.x.data(), root.s);
    return root;
}

// The run stands on `root`, or, where `target` comes first, there, and the root is kept.
AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::deliver(Root root, double target) {
    if (root.t <= target)
        return stand_on(std::move(root));
    pending_ = std::move(root);
    return row_at(target);
}

AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::stand_on(Root root) {
    if (stops_by(root.t, root.t))
        return stopped();
    std::copy(root.x.begin(), root.x.end(), state());
    if (columns_)
        columns_->take(root.t, std::move(root.s));
    for (const RootHit &hit : root.hits)
        count_a_crossing(hit, root.t);
    t_now_ = root.t;
    t_scanned_ = root.t;
    screen_->start_at(root.t, state());
    return AdvanceResult{AdvanceOutcome::Root, std::move(root.hits), root.root_tol};
}

// The run stands at `target`, at the end of CVODES' last step or before it.
AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::row_at(double target) {
    return row_at(target, target);
}

AdvanceResult CvodeSimulator::Impl::CvodesIntegrator::row_at(double target, double read_at) {
    if (stops_by(target))
        return stopped();
    if (!(read_at < t_internal_) ||
        CVodeGetDky(solver_.mem, static_cast<sunrealtype>(read_at), 0, solver_.y) != CV_SUCCESS)
        std::copy(x_internal_.begin(), x_internal_.end(), state());
    t_now_ = target;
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
        columns_->hold(t_internal_);
    begin_at(t_internal_);
}

// Whether `horizon`, the next stop or the end of the run, is too close to
// the end of the step just taken for CVODE to step there from a restart at
// that end. `target`, no later, is then taken as reached with the state
// there (contract D2 (a), as too_close() after a restart).
// CVODE is left as it is: the next advance() restarts it.
bool CvodeSimulator::Impl::CvodesIntegrator::reached_where_it_stands(double target,
                                                                     double horizon) {
    if (!(horizon - t_internal_ < near_output(t_internal_, horizon)))
        return false;
    std::copy(x_internal_.begin(), x_internal_.end(), state());
    refuse_an_output_inside_the_roundoff(impl_.model, t_internal_, solver_.y, target, solver_.rtol,
                                         solver_.atol, solver_.atol_v);
    if (columns_) {
        std::vector<double> s;
        columns_->read_on_step(t_internal_, x_internal_.data(), s);
        columns_->take(target, std::move(s));
    }
    t_now_ = target;
    return true;
}

} // namespace bngsim
