// The held engine's two integrators: CVODES as held::run steps it, in a plain run and in
// one that carries forward-sensitivity columns.

#pragma once

#include "held_engine.hpp"
#include "held_roots.hpp"
#include "integrator.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bngsim {

// CVODES under the held loop's Integrator interface (integrator.hpp), on the
// warm cache. Settings are the warm cache's, given by prepare_warm; counters
// are CVODES' own, banked across restarts by reinit_cvode and read by
// record_solver_stats.
class CvodeSimulator::Impl::CvodesIntegrator final : public Integrator {
  public:
    CvodesIntegrator(Impl &impl, WarmCache &w, double t0, double t_end, int max_steps,
                     WallClockBudget &budget, HeldRootRuntime *roots,
                     const std::vector<double> *branches)
        : impl_(impl), w_(w), n_(impl.model.n_species()), max_steps_(std::max(1, max_steps)),
          budget_(budget), roots_(roots), branches_(branches), t_end_(t_end), t_restart_(t0),
          t_now_(t0), t_internal_(t0), t_scanned_(t0),
          y_internal_(static_cast<std::size_t>(n_), 0.0) {
        std::copy(w_.y.data(), w_.y.data() + n_, y_internal_.begin());
        if (has_roots()) {
            const int m = roots_->n_cvode_roots;
            g_prev_.assign(static_cast<std::size_t>(m), 0.0);
            g_cur_.assign(static_cast<std::size_t>(m), 0.0);
            g_tmp_.assign(static_cast<std::size_t>(m), 0.0);
            rootsfound_.assign(static_cast<std::size_t>(m), 0);
            dky_tmp_ = NVectorGuard(N_VNew_Serial(static_cast<sunindextype>(n_), w_.ctx));
            roots_->eval_all_cvode(impl_.model, t0, w_.y.data(), g_prev_.data());
        }
    }

    int size() const override { return n_; }
    int columns() const override { return 0; }
    double time() const override { return t_now_; }
    double *state() override { return w_.y.data(); }
    const double *sensitivities() override { return nullptr; }

    // Stops at `t`, an output row's time inside the last step, with the state that step gives
    // there.
    AdvanceResult read_off_last_step(double t) {
        if (CVodeGetDky(w_.cvode_mem, static_cast<sunrealtype>(t), 0, w_.y) != CV_SUCCESS)
            std::copy(y_internal_.begin(), y_internal_.end(), w_.y.data());
        t_now_ = t;
        return AdvanceResult{};
    }

    AdvanceResult advance(double tout, double stop) override {
        void *mem = w_.cvode_mem;
        const double target = std::min(tout, stop);
        if (!has_roots()) {
            // Unrooted fast path: identical to #2052/#2054.
            int flag = std::isfinite(stop) ? CVodeSetStopTime(mem, stop) : CVodeClearStopTime(mem);
            if (flag != CV_SUCCESS)
                throw std::runtime_error("CVODES would not take the held run's stop time t = " +
                                         std::to_string(stop) + ": flag " + std::to_string(flag));
            refuse_a_restart_too_far(mem, impl_.model, w_.y, target, w_.rtol, w_.atol, w_.atol_vec);
            sunrealtype t_ret = 0.0;
            flag = CVode(mem, target, w_.y, &t_ret, CV_NORMAL);
            if (flag >= 0)
                refuse_a_clock_past_the_doubles(mem); // issue #1838
            retry_while_advancing(mem, target, w_.y, &t_ret, flag,
                                  "while integrating to the next output point or stop",
                                  w_.user_data, [this] {
                                      if (budget_.active())
                                          budget_.check();
                                  });
            if (flag < 0) {
                rethrow_pending_callback_error(w_.user_data);
                throw SolverFailure(cvode_failure_message(target, flag, w_.user_data),
                                    cvode_failure_flag(flag, w_.user_data));
            }
            stepped_ = true;
            t_now_ = target;
            return AdvanceResult{};
        }

        // Rooted path (issue #2055): CV_ONE_STEP + D14 step screen + pending root queue.
        if (pending_root_.active) {
            if (pending_root_.t <= target) {
                std::copy(pending_root_.y.begin(), pending_root_.y.end(), w_.y.data());
                t_now_ = pending_root_.t;
                t_scanned_ = t_now_;
                roots_->eval_all_cvode(impl_.model, t_now_, w_.y.data(), g_prev_.data());
                AdvanceResult out = std::move(pending_root_.result);
                pending_root_.active = false;
                return out;
            }
            // Intermediate output row lies strictly before the queued root:
            // interpolate directly without re-screening or overwriting pending_root_.
            return read_off_last_step(target);
        }

        const int m = roots_->n_cvode_roots;
        const double eps = std::numeric_limits<double>::epsilon();

        // If the previous root return did not trigger a restart (grazing touch
        // or 1-ulp bounce), finish screening [t_scanned_, t_internal_] using
        // CVODES's step interpolant rather than re-entering CVODES's cvRcheck2
        // (which raises CV_ILL_INPUT "Root found at and very near t" whenever
        // another root stays 0.0 in double precision across `smallh`).
        if (stepped_ && t_scanned_ < t_internal_) {
            sunrealtype h_s = 0.0;
            CVodeGetLastStep(mem, &h_s);
            const double h_last = std::fabs(static_cast<double>(h_s));
            const double root_tol =
                held::kHeldRootTolUlps * eps * (std::fabs(t_internal_) + h_last);
            roots_->eval_all_cvode(impl_.model, t_internal_, y_internal_.data(), g_cur_.data());
            double t_hit = std::numeric_limits<double>::infinity();
            std::vector<RootHit> hits;
            screen_step(mem, t_scanned_, t_internal_, root_tol, /*include_right_endpoint=*/true,
                        t_hit, hits);
            if (std::isfinite(t_hit) && !hits.empty()) {
                std::vector<double> y_hit(static_cast<std::size_t>(n_), 0.0);
                if (CVodeGetDky(mem, static_cast<sunrealtype>(t_hit), 0, dky_tmp_) == CV_SUCCESS) {
                    const double *yh = N_VGetArrayPointer(dky_tmp_);
                    std::copy(yh, yh + n_, y_hit.begin());
                } else {
                    std::copy(y_internal_.begin(), y_internal_.end(), y_hit.begin());
                }
                if (t_hit <= target) {
                    std::copy(y_hit.begin(), y_hit.end(), w_.y.data());
                    t_now_ = t_hit;
                    t_scanned_ = t_hit;
                    roots_->eval_all_cvode(impl_.model, t_hit, w_.y.data(), g_prev_.data());
                    return AdvanceResult{AdvanceOutcome::Root, std::move(hits), root_tol};
                }
                pending_root_.active = true;
                pending_root_.t = t_hit;
                pending_root_.y = std::move(y_hit);
                pending_root_.result =
                    AdvanceResult{AdvanceOutcome::Root, std::move(hits), root_tol};
                return read_off_last_step(target);
            }
            // The branch was kept at the last root, so the flow there leads back to
            // its own side, and yet the rest of the step ends across: the step
            // went over by its own error. It is taken again from the root, or the
            // run would stay on the wrong side, where no step looks for a crossing.
            if (roots_->goes_on_across(g_prev_, g_cur_)) {
                if (target - t_now_ < near_output(t_now_, target)) {
                    t_now_ = target;
                    return AdvanceResult{};
                }
                restart(t_now_, w_.y.data(), nullptr);
            } else {
                g_prev_ = g_cur_;
                t_scanned_ = t_internal_;
            }
        }

        if (stepped_ && t_internal_ >= target) {
            if (target == t_internal_) {
                std::copy(y_internal_.begin(), y_internal_.end(), w_.y.data());
            } else if (CVodeGetDky(mem, static_cast<sunrealtype>(target), 0, w_.y) != CV_SUCCESS) {
                std::copy(y_internal_.begin(), y_internal_.end(), w_.y.data());
            }
            t_now_ = target;
            return AdvanceResult{};
        }

        // Pass the next scheduled stop (or the run horizon t_end_), never an
        // intermediate output row, as CV_ONE_STEP's tout so CVODES's initial
        // step estimate cvHin is independent of output sampling (contract G6).
        const double cv_tout = std::max(target, std::isfinite(stop) ? stop : t_end_);

        // If CVODES paused mid-step at a CV_ROOT_RETURN that we screened past
        // without restarting, reinit cleanly at (t_internal_, y_internal_) so
        // CVODES steps forward from t_b without triggering cvRcheck2 CLOSERT.
        if (cvode_mid_step_) {
            std::copy(y_internal_.begin(), y_internal_.end(), w_.y.data());
            if (reached_where_it_stands(target, cv_tout))
                return AdvanceResult{};
            const int rflag = impl_.reinit_cvode(mem, t_internal_, w_.y);
            if (rflag != CV_SUCCESS)
                throw std::runtime_error(
                    "CVodeReInit failed resuming past root at t = " + std::to_string(t_internal_) +
                    ": flag " + std::to_string(rflag));
            t_restart_ = t_internal_;
            t_scanned_ = t_internal_;
            cvode_mid_step_ = false;
            roots_->eval_all_cvode(impl_.model, t_internal_, w_.y.data(), g_prev_.data());
        }

        int flag = std::isfinite(stop) ? CVodeSetStopTime(mem, stop) : CVodeClearStopTime(mem);
        if (flag != CV_SUCCESS)
            throw std::runtime_error("CVODES would not take the held run's stop time t = " +
                                     std::to_string(stop) + ": flag " + std::to_string(flag));

        int stagnant_steps = 0;
        double t_prev_step = t_internal_;
        while (true) {
            if (budget_.active())
                budget_.check();
            const double first_tout = held_first_step_target(
                mem, impl_.model, w_.y, target, cv_tout, w_.rtol, w_.atol, w_.atol_vec);
            sunrealtype t_ret = 0.0;
            flag = CVode(mem, first_tout, w_.y, &t_ret, CV_ONE_STEP);
            if (flag >= 0)
                refuse_a_clock_past_the_doubles(mem); // issue #1838
            if (flag < 0) {
                // Check D8 branch_not_finite before throwing a generic CVODE error.
                if (w_.user_data.nonfinite_witness.captured && branches_ != nullptr) {
                    maybe_refuse_d8_branch(impl_.model, roots_, *branches_,
                                           w_.user_data.nonfinite_witness.t,
                                           w_.user_data.nonfinite_witness.y.data());
                }
                rethrow_pending_callback_error(w_.user_data);
                throw SolverFailure(cvode_failure_message(target, flag, w_.user_data),
                                    cvode_failure_flag(flag, w_.user_data));
            }

            sunrealtype tn_s = 0.0;
            sunrealtype h_s = 0.0;
            CVodeGetCurrentTime(mem, &tn_s);
            CVodeGetLastStep(mem, &h_s);
            const double t_b = static_cast<double>(tn_s);
            const double h_last = std::fabs(static_cast<double>(h_s));
            if (flag != CV_ROOT_RETURN && flag != CV_TSTOP_RETURN && !(t_b > t_prev_step)) {
                if (++stagnant_steps >= max_steps_) {
                    throw SolverFailure(
                        "CVODE stalled at t = " + std::to_string(t_b) +
                            ": step size collapsed below double precision (t + h == t) for " +
                            std::to_string(stagnant_steps) + " consecutive steps.",
                        "stalled");
                }
            } else {
                stagnant_steps = 0;
                t_prev_step = t_b;
            }
            const double t_a = std::max(t_scanned_, std::max(t_restart_, t_b - h_last));
            const double root_tol = held::kHeldRootTolUlps * eps * (std::fabs(t_b) + h_last);

            t_internal_ = t_b;
            cvode_mid_step_ = (flag == CV_ROOT_RETURN);
            if (flag == CV_ROOT_RETURN) {
                if (CVodeGetDky(mem, static_cast<sunrealtype>(t_b), 0, dky_tmp_) == CV_SUCCESS) {
                    const double *yb = N_VGetArrayPointer(dky_tmp_);
                    std::copy(yb, yb + n_, y_internal_.begin());
                } else {
                    std::copy(w_.y.data(), w_.y.data() + n_, y_internal_.begin());
                }
            } else {
                std::copy(w_.y.data(), w_.y.data() + n_, y_internal_.begin());
            }

            const double t_screen_end = (flag == CV_ROOT_RETURN) ? static_cast<double>(t_ret) : t_b;
            if (flag == CV_ROOT_RETURN) {
                roots_->eval_all_cvode(impl_.model, t_screen_end, w_.y.data(), g_cur_.data());
            } else {
                roots_->eval_all_cvode(impl_.model, t_b, y_internal_.data(), g_cur_.data());
            }

            // Screen [t_a, t_screen_end] for parked-root exits and D14 interior pairs.
            double t_screen_hit = std::numeric_limits<double>::infinity();
            std::vector<RootHit> screen_hits;
            if (t_screen_end > t_a) {
                screen_step(mem, t_a, t_screen_end, root_tol, /*include_right_endpoint=*/false,
                            t_screen_hit, screen_hits);
            }

            const bool cvode_root = (flag == CV_ROOT_RETURN);
            const double t_cvode = static_cast<double>(t_ret);
            std::vector<RootHit> cvode_hits;
            if (cvode_root) {
                CVodeGetRootInfo(mem, rootsfound_.data());
                for (int j = 0; j < m; ++j) {
                    const int dir = rootsfound_[static_cast<std::size_t>(j)];
                    if (dir == 0)
                        continue;
                    // Ignore a stale re-crossing from a 1-ulp-short restart
                    // onto the side the branch already holds (e.g.
                    // BIOMD0000000696's |x9 - 9000| > 1e-15 where 1 ulp >> 1e-15).
                    if (!roots_->is_crossing_root(j, static_cast<double>(dir)))
                        continue;
                    int surf = -1, bnd = 0;
                    roots_->decode_cvode_slot(j, surf, bnd);
                    const int ev_idx = roots_->decode_event_idx(j);
                    if (surf >= 0 || ev_idx >= 0) {
                        cvode_hits.push_back(RootHit{surf, bnd, dir, false, false, ev_idx});
                    }
                }
            }
            const bool has_cvode_hit = !cvode_hits.empty();
            const bool screen_earlier = std::isfinite(t_screen_hit) &&
                                        (!has_cvode_hit || t_screen_hit < t_cvode - root_tol);

            if (screen_earlier || has_cvode_hit) {
                double t_hit = t_cvode;
                std::vector<RootHit> hits;
                std::vector<double> y_hit(static_cast<std::size_t>(n_), 0.0);

                if (screen_earlier) {
                    t_hit = t_screen_hit;
                    hits = std::move(screen_hits);
                    if (CVodeGetDky(mem, static_cast<sunrealtype>(t_hit), 0, dky_tmp_) ==
                        CV_SUCCESS) {
                        const double *yh = N_VGetArrayPointer(dky_tmp_);
                        std::copy(yh, yh + n_, y_hit.begin());
                    } else {
                        std::copy(y_internal_.begin(), y_internal_.end(), y_hit.begin());
                    }
                } else {
                    t_hit = t_cvode;
                    std::copy(w_.y.data(), w_.y.data() + n_, y_hit.begin());
                    hits = std::move(cvode_hits);
                    // G7 step 1: include any other root crossing within root_tol of t_cvode.
                    const double t_hi = std::min(t_b, t_cvode + root_tol);
                    if (t_hi > t_cvode && CVodeGetDky(mem, static_cast<sunrealtype>(t_hi), 0,
                                                      dky_tmp_) == CV_SUCCESS) {
                        roots_->eval_all_cvode(impl_.model, t_hi, N_VGetArrayPointer(dky_tmp_),
                                               g_tmp_.data());
                        for (int j = 0; j < m; ++j) {
                            if (rootsfound_[static_cast<std::size_t>(j)] != 0)
                                continue;
                            const double g0 = g_cur_[static_cast<std::size_t>(j)];
                            const double g1 = g_tmp_[static_cast<std::size_t>(j)];
                            if (std::isfinite(g0) && std::isfinite(g1) &&
                                ((g0 < 0.0 && g1 >= 0.0) || (g0 > 0.0 && g1 <= 0.0))) {
                                const int dir = g1 >= g0 ? +1 : -1;
                                if (!roots_->is_crossing_root(j, static_cast<double>(dir)))
                                    continue;
                                int surf = -1, bnd = 0;
                                roots_->decode_cvode_slot(j, surf, bnd);
                                const int ev_idx = roots_->decode_event_idx(j);
                                if (surf >= 0 || ev_idx >= 0) {
                                    hits.push_back(RootHit{surf, bnd, dir, false, false, ev_idx});
                                }
                            }
                        }
                    }
                }

                stepped_ = true;
                if (t_hit <= target) {
                    std::copy(y_hit.begin(), y_hit.end(), w_.y.data());
                    t_now_ = t_hit;
                    t_scanned_ = t_hit;
                    roots_->eval_all_cvode(impl_.model, t_hit, w_.y.data(), g_prev_.data());
                    return AdvanceResult{AdvanceOutcome::Root, std::move(hits), root_tol};
                }
                // Root lies strictly after `target` (an output time): queue it and return target.
                pending_root_.active = true;
                pending_root_.t = t_hit;
                pending_root_.y = std::move(y_hit);
                pending_root_.result =
                    AdvanceResult{AdvanceOutcome::Root, std::move(hits), root_tol};
                return read_off_last_step(target);
            }

            // No root on [t_a, t_screen_end].
            g_prev_ = g_cur_;
            t_scanned_ = t_screen_end;
            stepped_ = true;
            if (cvode_mid_step_) {
                // Filtered out a stale non-exiting CVODE root at t_ret < t_b:
                // screen [t_ret, t_b] directly with the interpolant, then
                // reinit at t_b instead of re-entering CVODES's cvRcheck2.
                roots_->eval_all_cvode(impl_.model, t_b, y_internal_.data(), g_cur_.data());
                double t_rem_hit = std::numeric_limits<double>::infinity();
                std::vector<RootHit> rem_hits;
                screen_step(mem, t_scanned_, t_b, root_tol, /*include_right_endpoint=*/true,
                            t_rem_hit, rem_hits);
                if (std::isfinite(t_rem_hit) && !rem_hits.empty()) {
                    std::vector<double> y_hit(static_cast<std::size_t>(n_), 0.0);
                    if (CVodeGetDky(mem, static_cast<sunrealtype>(t_rem_hit), 0, dky_tmp_) ==
                        CV_SUCCESS) {
                        const double *yh = N_VGetArrayPointer(dky_tmp_);
                        std::copy(yh, yh + n_, y_hit.begin());
                    } else {
                        std::copy(y_internal_.begin(), y_internal_.end(), y_hit.begin());
                    }
                    if (t_rem_hit <= target) {
                        std::copy(y_hit.begin(), y_hit.end(), w_.y.data());
                        t_now_ = t_rem_hit;
                        t_scanned_ = t_rem_hit;
                        roots_->eval_all_cvode(impl_.model, t_rem_hit, w_.y.data(), g_prev_.data());
                        return AdvanceResult{AdvanceOutcome::Root, std::move(rem_hits), root_tol};
                    }
                    pending_root_.active = true;
                    pending_root_.t = t_rem_hit;
                    pending_root_.y = std::move(y_hit);
                    pending_root_.result =
                        AdvanceResult{AdvanceOutcome::Root, std::move(rem_hits), root_tol};
                    return read_off_last_step(target);
                }
                g_prev_ = g_cur_;
                t_scanned_ = t_b;
                if (t_b >= target) {
                    if (t_b > target) {
                        if (CVodeGetDky(mem, static_cast<sunrealtype>(target), 0, w_.y) !=
                            CV_SUCCESS) {
                            std::copy(y_internal_.begin(), y_internal_.end(), w_.y.data());
                        }
                    } else {
                        std::copy(y_internal_.begin(), y_internal_.end(), w_.y.data());
                    }
                    t_now_ = target;
                    return AdvanceResult{};
                }
                std::copy(y_internal_.begin(), y_internal_.end(), w_.y.data());
                if (reached_where_it_stands(target, cv_tout))
                    return AdvanceResult{};
                const int rflag = impl_.reinit_cvode(mem, t_b, w_.y);
                if (rflag != CV_SUCCESS)
                    throw std::runtime_error(
                        "CVodeReInit failed resuming past root at t = " + std::to_string(t_b) +
                        ": flag " + std::to_string(rflag));
                if (std::isfinite(stop))
                    CVodeSetStopTime(mem, stop);
                t_restart_ = t_b;
                cvode_mid_step_ = false;
                roots_->eval_all_cvode(impl_.model, t_b, w_.y.data(), g_prev_.data());
                continue;
            }
            if (t_b >= target || flag == CV_TSTOP_RETURN) {
                if (t_b > target) {
                    if (CVodeGetDky(mem, static_cast<sunrealtype>(target), 0, w_.y) != CV_SUCCESS) {
                        std::copy(y_internal_.begin(), y_internal_.end(), w_.y.data());
                    }
                } else {
                    std::copy(y_internal_.begin(), y_internal_.end(), w_.y.data());
                }
                t_now_ = target;
                return AdvanceResult{};
            }
        }
    }

    void restart(double t, const double *x, const double * /*s*/) override {
        double *y = w_.y.data();
        if (x != y)
            std::copy(x, x + n_, y);
        std::copy(y, y + n_, y_internal_.begin());
        pending_root_.active = false;
        restart_limit_.active = false;
        w_.user_data.nonfinite_witness = {};
        void *mem = w_.cvode_mem;
        CVodeClearStopTime(mem);
        const int flag = impl_.reinit_cvode(mem, t, w_.y);
        if (flag != CV_SUCCESS)
            throw std::runtime_error("CVodeReInit failed at the held run's restart at t = " +
                                     std::to_string(t) + ": flag " + std::to_string(flag));
        t_restart_ = t;
        t_now_ = t;
        t_internal_ = t;
        t_scanned_ = t;
        cvode_mid_step_ = false;
        stepped_ = false;
        if (has_roots()) {
            roots_->eval_all_cvode(impl_.model, t, y, g_prev_.data());
        }
    }

    // The band the warm path takes a row inside before its first step
    // (near_output; issue #1501), after any restart.
    bool too_close(double t) const override {
        return !stepped_ && (t <= t_restart_ || t - t_restart_ < near_output(t_restart_, t));
    }

    // The interpreted right-hand side: CVODES' own callbacks keep counts and
    // retry a value that is not finite on a clamped state, and neither may
    // happen outside a step.
    bool flows(double t, const double *x, double *f, const double * /*s*/,
               double * /*fs*/) override {
        impl_.model.compute_derivs(t, x, f);
        return false;
    }

    void flows_with_scale(double t, const double *x, double *f, double *f_scale,
                          std::size_t *f_terms) override {
        if (impl_.model.uses_rateof())
            impl_.model.refresh_rateof_derivs(t, x);
        impl_.model.compute_flux_split(t, x, nullptr, f, f_scale);
        for (int i = 0; i < n_; ++i) {
            const double af = std::fabs(f[i]);
            if (f_scale[i] > af) {
                f_terms[i] = 2;
            } else {
                f_scale[i] = af;
                f_terms[i] = af > 0.0 ? 1 : 0;
            }
        }
        if (roots_ != nullptr && !roots_->flow_scales.empty()) {
            auto &eval = impl_.model.evaluator();
            for (const auto &fs : roots_->flow_scales) {
                if (fs.species >= 0 && fs.species < n_ && fs.expr_id >= 0) {
                    const double s = std::fabs(eval.evaluate(fs.expr_id));
                    if (std::isfinite(s) && s > f_scale[fs.species]) {
                        f_scale[fs.species] = s;
                        if (s > std::fabs(f[fs.species]))
                            f_terms[fs.species] = 2;
                    }
                }
            }
        }
    }

    void set_restart_limit(double t, const double *x, const double *f_limit) override {
        restart_limit_.active = true;
        restart_limit_.t = t;
        restart_limit_.x.assign(x, x + n_);
        restart_limit_.f.assign(f_limit, f_limit + n_);
    }

    const HeldRestartLimit *restart_limit_ptr() const { return &restart_limit_; }

    // A compiled right-hand side reads the parameters from its own buffer.
    void parameters_changed() override {
        if (w_.user_data.codegen_param_values == nullptr)
            return;
        const auto &params = impl_.model.parameters();
        for (std::size_t i = 0; i < params.size() && i < w_.codegen_param_buf.size(); ++i)
            w_.codegen_param_buf[i] = params[i].value;
    }

  private:
    // Whether `horizon`, the next stop or the end of the run, is too close to
    // the end of the step just taken for CVODE to step there from a restart at
    // that end. `target`, no later, is then taken as reached with the state
    // there, which w_.y holds (contract D2 (a), as too_close() after a restart).
    // CVODE is left as it is: the next advance() restarts it.
    bool reached_where_it_stands(double target, double horizon) {
        if (!(horizon - t_internal_ < near_output(t_internal_, horizon)))
            return false;
        refuse_an_output_inside_the_roundoff(impl_.model, t_internal_, w_.y, target, w_.rtol,
                                             w_.atol, w_.atol_vec);
        t_now_ = target;
        return true;
    }

    bool has_roots() const { return roots_ != nullptr && roots_->n_cvode_roots > 0; }

    // Evaluates all CVODES roots at time `t` on CVODES's interpolant into `out`.
    bool eval_dky_roots(void *mem, double t, std::vector<double> &out) {
        if (CVodeGetDky(mem, static_cast<sunrealtype>(t), 0, dky_tmp_) != CV_SUCCESS)
            return false;
        roots_->eval_all_cvode(impl_.model, t, N_VGetArrayPointer(dky_tmp_), out.data());
        return true;
    }

    // Bisects a sign-change bracket [lo, hi] for CVODES root slot `j` down to
    // `root_tol`, returning the far end `hi` (contract G3).
    double bisect_sign(void *mem, int j, double lo, double hi, double g_lo, double root_tol) {
        const auto uj = static_cast<std::size_t>(j);
        for (int iter = 0; iter < 100 && hi - lo > root_tol; ++iter) {
            const double mid = 0.5 * (lo + hi);
            if (!(mid > lo && mid < hi))
                break;
            if (!eval_dky_roots(mem, mid, g_tmp_))
                break;
            const double gm = g_tmp_[uj];
            if (!std::isfinite(gm))
                break;
            if (gm == 0.0 || (gm > 0.0) != (g_lo > 0.0)) {
                hi = mid;
            } else {
                lo = mid;
                g_lo = gm;
            }
        }
        return hi;
    }

    // Bisects a parked-exit bracket [lo, hi] where g_j(lo) == 0 and g_j(hi) is
    // strictly on the wrong side of the held branch.
    double bisect_parked_exit(void *mem, int j, double lo, double hi, double root_tol) {
        const auto uj = static_cast<std::size_t>(j);
        for (int iter = 0; iter < 100 && hi - lo > root_tol; ++iter) {
            const double mid = 0.5 * (lo + hi);
            if (!(mid > lo && mid < hi))
                break;
            if (!eval_dky_roots(mem, mid, g_tmp_))
                break;
            if (roots_->is_wrong_side(j, g_tmp_[uj])) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        return hi;
    }

    // D14 step screen + parked-exit detector on [t_a, t_b].
    void screen_step(void *mem, double t_a, double t_b, double root_tol,
                     bool include_right_endpoint, double &t_best, std::vector<RootHit> &best_hits) {
        t_best = std::numeric_limits<double>::infinity();
        best_hits.clear();
        const int m = roots_->n_cvode_roots;
        const int n_pts = held::kHeldScreenPoints;

        // Sample all roots once at each strictly interior point (deduplicating
        // sub-ulp intervals so bisection never runs on a zero-width bracket),
        // reusing flat member buffer `g_pts_buf_` to avoid per-step allocations.
        t_pts_buf_.clear();
        t_pts_buf_.push_back(t_a);
        for (int p = 1; p <= n_pts; ++p) {
            const double frac = static_cast<double>(p) / static_cast<double>(n_pts + 1);
            const double tp = t_a + frac * (t_b - t_a);
            if (tp > t_pts_buf_.back() && tp < t_b)
                t_pts_buf_.push_back(tp);
        }
        t_pts_buf_.push_back(t_b);
        const int n_total = static_cast<int>(t_pts_buf_.size());
        const int n_int = n_total - 2;
        const auto um = static_cast<std::size_t>(m);
        g_pts_buf_.assign(static_cast<std::size_t>(n_total) * um,
                          std::numeric_limits<double>::quiet_NaN());
        std::copy(g_prev_.begin(), g_prev_.end(), g_pts_buf_.begin());
        std::copy(g_cur_.begin(), g_cur_.end(),
                  g_pts_buf_.begin() + static_cast<std::ptrdiff_t>((n_total - 1) * m));
        for (int p = 1; p <= n_int; ++p) {
            if (eval_dky_roots(mem, t_pts_buf_[static_cast<std::size_t>(p)], g_tmp_)) {
                std::copy(g_tmp_.begin(), g_tmp_.end(),
                          g_pts_buf_.begin() + static_cast<std::ptrdiff_t>(p * m));
            }
        }
        auto g_at = [&](int p, std::size_t uj) -> double {
            return g_pts_buf_[static_cast<std::size_t>(p) * um + uj];
        };

        struct Cand {
            double t;
            int surface;
            int boundary;
            int direction;
            bool parked_exit;
            int event_idx;
        };
        std::vector<Cand> cands;
        const double inv_phi = 0.6180339887498949;

        const int p_end = include_right_endpoint ? (n_int + 1) : n_int;
        for (int j = 0; j < m; ++j) {
            const auto uj = static_cast<std::size_t>(j);
            const double g0 = g_at(0, uj);
            if (!std::isfinite(g0))
                continue;

            if (g0 == 0.0) {
                // Parked at t_a: look for first point where g leaves 0 onto the wrong side.
                for (int p = 1; p <= n_int + 1; ++p) {
                    const double gp = g_at(p, uj);
                    if (roots_->is_wrong_side(j, gp)) {
                        double t_loc =
                            bisect_parked_exit(mem, j, t_pts_buf_[static_cast<std::size_t>(p - 1)],
                                               t_pts_buf_[static_cast<std::size_t>(p)], root_tol);
                        if (t_loc <= t_a && t_b > t_a)
                            t_loc = std::nextafter(t_a, t_b);
                        int surf = -1, bnd = 0;
                        roots_->decode_cvode_slot(j, surf, bnd);
                        const int ev_idx = roots_->decode_event_idx(j);
                        if (surf >= 0 || ev_idx >= 0) {
                            cands.push_back(Cand{t_loc, surf, bnd, gp > 0.0 ? +1 : -1,
                                                 surf >= 0 && bnd == 0, ev_idx});
                        }
                        break;
                    }
                }
                continue;
            }

            if (roots_->is_wrong_side(j, g0)) {
                bool further = false;
                const int p =
                    roots_->first_exit(j, n_int + 1, !include_right_endpoint, g_at, further);
                if (p > 0) {
                    const double lo = t_pts_buf_[static_cast<std::size_t>(p - 1)];
                    const double hi = t_pts_buf_[static_cast<std::size_t>(p)];
                    const double g_lo = g_at(p - 1, uj);
                    double t_loc = further ? hi : bisect_sign(mem, j, lo, hi, g_lo, root_tol);
                    if (t_loc <= t_a && t_b > t_a)
                        t_loc = std::nextafter(t_a, t_b);
                    int surf = -1, bnd = 0;
                    roots_->decode_cvode_slot(j, surf, bnd);
                    const int dir =
                        further ? (g_at(p, uj) > 0.0 ? +1 : -1) : (g_lo > 0.0 ? -1 : +1);
                    cands.push_back(Cand{t_loc, surf, bnd, dir, further && bnd == 0,
                                         roots_->decode_event_idx(j)});
                }
                continue;
            }

            // Off surface at t_a: look for first sign change or zero hit that
            // actually leaves/visits a new branch (including Eq/Ne crossing 0).
            const double s0 = g0 > 0.0 ? 1.0 : -1.0;
            if (!roots_->is_crossing_root(j, -s0))
                continue;
            bool found = false;
            int min_p = -1;
            double min_abs = std::numeric_limits<double>::infinity();

            for (int p = 1; p <= p_end; ++p) {
                const double gp = g_at(p, uj);
                if (!std::isfinite(gp))
                    continue;
                if (gp * s0 <= 0.0) {
                    const double g_lo = g_at(p - 1, uj);
                    double t_loc =
                        bisect_sign(mem, j, t_pts_buf_[static_cast<std::size_t>(p - 1)],
                                    t_pts_buf_[static_cast<std::size_t>(p)], g_lo, root_tol);
                    if (t_loc <= t_a && t_b > t_a)
                        t_loc = std::nextafter(t_a, t_b);
                    int surf = -1, bnd = 0;
                    roots_->decode_cvode_slot(j, surf, bnd);
                    const int ev_idx = roots_->decode_event_idx(j);
                    if (surf >= 0 || ev_idx >= 0) {
                        cands.push_back(Cand{t_loc, surf, bnd, s0 > 0.0 ? -1 : +1, false, ev_idx});
                    }
                    found = true;
                    break;
                }
                if (p <= n_int) {
                    const double ag = std::fabs(gp);
                    if (ag < min_abs) {
                        min_abs = ag;
                        min_p = p;
                    }
                }
            }

            // Narrow dip between adjacent screen points (e.g. graze_close): golden-section search.
            if (!found && min_p >= 1) {
                const double g_left = g_at(min_p - 1, uj);
                const double g_right = g_at(min_p + 1, uj);
                if (std::isfinite(g_left) && std::isfinite(g_right) && g_left * s0 > 0.0 &&
                    g_right * s0 > 0.0 &&
                    min_abs < std::min(std::fabs(g_left), std::fabs(g_right))) {
                    double a = t_pts_buf_[static_cast<std::size_t>(min_p - 1)];
                    double b = t_pts_buf_[static_cast<std::size_t>(min_p + 1)];
                    double c = b - inv_phi * (b - a);
                    double d = a + inv_phi * (b - a);
                    auto eval_scaled = [&](double t_probe) {
                        if (eval_dky_roots(mem, t_probe, g_tmp_) && std::isfinite(g_tmp_[uj]))
                            return g_tmp_[uj] * s0;
                        return std::numeric_limits<double>::infinity();
                    };
                    double fc = eval_scaled(c);
                    double fd = eval_scaled(d);
                    for (int it = 0; it < held::kHeldScreenGolden; ++it) {
                        if (fc <= 0.0 || fd <= 0.0) {
                            const double t_cross = fc <= 0.0 ? c : d;
                            double t_loc = bisect_sign(mem, j, a, t_cross, g_left, root_tol);
                            if (t_loc <= t_a && t_b > t_a)
                                t_loc = std::nextafter(t_a, t_b);
                            int surf = -1, bnd = 0;
                            roots_->decode_cvode_slot(j, surf, bnd);
                            const int ev_idx = roots_->decode_event_idx(j);
                            if (surf >= 0 || ev_idx >= 0) {
                                cands.push_back(
                                    Cand{t_loc, surf, bnd, s0 > 0.0 ? -1 : +1, false, ev_idx});
                            }
                            break;
                        }
                        if (fc < fd) {
                            b = d;
                            d = c;
                            fd = fc;
                            c = b - inv_phi * (b - a);
                            fc = eval_scaled(c);
                        } else {
                            a = c;
                            c = d;
                            fc = fd;
                            d = a + inv_phi * (b - a);
                            fd = eval_scaled(d);
                        }
                    }
                }
            }
        }

        if (cands.empty())
            return;
        for (const Cand &c : cands)
            if (c.t < t_best)
                t_best = c.t;
        for (const Cand &c : cands) {
            if (c.t <= t_best + root_tol)
                best_hits.push_back(
                    RootHit{c.surface, c.boundary, c.direction, c.parked_exit, false, c.event_idx});
        }
    }

    struct PendingRoot {
        bool active = false;
        double t = 0.0;
        std::vector<double> y;
        AdvanceResult result;
    };

    Impl &impl_;
    WarmCache &w_;
    int n_;
    int max_steps_;
    WallClockBudget &budget_;
    HeldRootRuntime *roots_ = nullptr;
    const std::vector<double> *branches_ = nullptr;
    double t_end_;
    double t_restart_;
    double t_now_;
    double t_internal_;
    double t_scanned_;
    bool cvode_mid_step_ = false;
    bool stepped_ = false;
    std::vector<double> y_internal_;
    std::vector<double> g_prev_;
    std::vector<double> g_cur_;
    std::vector<double> g_tmp_;
    std::vector<double> t_pts_buf_;
    std::vector<double> g_pts_buf_;
    std::vector<int> rootsfound_;
    NVectorGuard dky_tmp_;
    PendingRoot pending_root_;
    HeldRestartLimit restart_limit_;
};

// ─── The held engine with forward-sensitivity columns (issue #2052) ─────────
//
// CVODES and its columns under the held loop's Integrator interface
// (integrator.hpp), built as run() builds a sensitivity run and stepped as
// run() steps one with no switch: one CVode call to each target in
// CV_NORMAL, the error floor's ladder taken in single steps (issue #177), and
// the columns read at a row by CVodeGetSensDky. So a plan with no instants and
// no stops gives run()'s columns to the bit. At a restart the columns are
// handed to CVODES with the state (CVodeSensReInit), and until the next step
// they are the ones handed: CVODES cannot interpolate before it has stepped.
//
// A column whose crossing is the edge of a power that is singular there has a
// forcing no step resolves: ∂f/∂p unbounded past an opening edge, or before a
// closing one. As run() does (issue #545, see ComovingFrames), such a column
// is carried in a frame that moves with the edge, V = S + c·f with c the rate
// at which its parameter moves the crossing (HeldFlip::moves), and CVODES
// integrates V on the comoving right-hand side, whose forcing is bounded. The
// loop never sees V: sensitivities() reads S = V − c·f, against f on the
// branches V was integrated on, and restart() takes S. A column enters at a
// restart on an instant whose crossing it moves at one of its parameter's
// cases' c (the case's own c, the emitted number); ahead of a crossing whose
// approach is singular, at a stop of the integrator's own a sixteenth of the
// stretch short of it; and every frame is left at the next restart, or at
// such a stop short of a crossing that is not every frame's own. Those stops
// are restarts inside advance(), between the loop's: nothing flips there,
// and the loop is not told of them.
class CvodeSimulator::Impl::CvodesColumnsIntegrator final : public Integrator {
  public:
    CvodesColumnsIntegrator(Impl &impl, void *mem, SUNContext ctx, N_Vector y, CvodeUserData &data,
                            SensitivityState &sens, std::vector<double> &codegen_param_buf,
                            WallClockBudget &budget, double t0, double t_end, int max_steps,
                            std::vector<double> rungs, double last_moving_instant, double rtol,
                            double atol, const std::vector<double> &atol_v, const HeldPlan &plan,
                            HeldRootRuntime *roots, const std::vector<double> *branches)
        : impl_(impl), mem_(mem), ctx_(ctx), y_(y), data_(data), sens_(sens),
          codegen_param_buf_(codegen_param_buf), budget_(budget), rungs_(std::move(rungs)),
          last_moving_instant_(last_moving_instant), rtol_(rtol), atol_(atol), atol_v_(atol_v),
          n_(impl.model.n_species()), nc_(sens.n_total), max_steps_(std::max(1, max_steps)),
          roots_(roots), branches_(branches), t_end_(t_end), t_restart_(t0), t_now_(t0),
          t_internal_(t0), t_scanned_(t0),
          cols_(static_cast<std::size_t>(n_) * static_cast<std::size_t>(nc_)),
          y_internal_(static_cast<std::size_t>(n_), 0.0) {
        const double *y0 = N_VGetArrayPointer(y_);
        std::copy(y0, y0 + n_, y_internal_.begin());
        // The seed setup_forward_sensitivities gave CVODES.
        for (int c = 0; c < nc_; ++c) {
            const double *col = N_VGetArrayPointer(sens_.yS[c]);
            std::copy(col, col + n_, cols_.begin() + static_cast<std::ptrdiff_t>(c) * n_);
        }
        if (has_roots()) {
            const int m = roots_->n_cvode_roots;
            g_prev_.assign(static_cast<std::size_t>(m), 0.0);
            g_cur_.assign(static_cast<std::size_t>(m), 0.0);
            g_tmp_.assign(static_cast<std::size_t>(m), 0.0);
            rootsfound_.assign(static_cast<std::size_t>(m), 0);
            dky_tmp_ = NVectorGuard(N_VNew_Serial(static_cast<sunindextype>(n_), ctx_));
            impl_.restore_nominal_params(sens_);
            roots_->eval_all_cvode(impl_.model, t0, y0, g_prev_.data());
        }
        // The places the loop restarts at: an instant with a flip the system
        // reads, and a smooth pulse's stop; one entry where both are on one
        // double, as the loop takes them.
        for (const HeldInstant &in : plan.instants)
            if (std::any_of(in.flips.begin(), in.flips.end(),
                            [](const HeldFlip &fl) { return fl.in_rhs; }))
                crossings_.push_back({in.t, &in});
        for (double t : plan.stops)
            if (t > t0)
                crossings_.push_back({t, nullptr});
        std::stable_sort(
            crossings_.begin(), crossings_.end(), [](const Crossing &a, const Crossing &b) {
                return a.t < b.t || (a.t == b.t && a.instant != nullptr && b.instant == nullptr);
            });
        crossings_.erase(
            std::unique(crossings_.begin(), crossings_.end(),
                        [](const Crossing &a, const Crossing &b) { return a.t == b.t; }),
            crossings_.end());
        plan_frame_stop(t0);
    }

    int size() const override { return n_; }
    int columns() const override { return nc_; }
    double time() const override { return t_now_; }
    double *state() override { return N_VGetArrayPointer(y_); }

    // The columns at time(): read from CVODES where it has stepped since the
    // last restart, as run() reads a row's; else the ones it was handed.
    // CVODES' own array (sens.yS) is left holding them, as run() leaves it,
    // for the error floor's refresh and the carried seed. A column in a frame
    // is read as S = V − c·f, with f on the branches V was integrated on:
    // read once a time, at the end of advance(), before the loop flips a slot
    // there. sens.yS keeps V, as run() keeps it (comoving_read_plain).
    const double *sensitivities() override {
        if (!stepped_ || read_at_ == t_now_)
            return cols_.data();
        const int flag = CVodeGetSensDky(mem_, t_now_, 0, sens_.yS.arr);
        if (flag != CV_SUCCESS) {
            // Never recorded as the zeros a buffer starts as (issue #1301).
            std::ostringstream msg;
            msg << "CVODES could not read the sensitivities at t=" << std::setprecision(17)
                << t_now_ << ", flag " << flag << ": its interpolation does not reach that time.";
            throw std::runtime_error(msg.str());
        }
        for (int c = 0; c < nc_; ++c) {
            const double *col = N_VGetArrayPointer(sens_.yS[c]);
            std::copy(col, col + n_, cols_.begin() + static_cast<std::ptrdiff_t>(c) * n_);
        }
        if (sens_.comoving.n_active > 0) {
            f_at(t_now_, state(), f_scratch_);
            shift_frames(cols_.data(), f_scratch_, -1.0);
        }
        read_at_ = t_now_;
        return cols_.data();
    }

    // As run() integrates to an output with columns, the stop set as the
    // plain held run sets it (CvodesIntegrator::advance). A stop the frames
    // asked for on the way is taken first.
    AdvanceResult advance(double tout, double stop) override {
        const double target = std::min(tout, stop);
        read_at_ = std::numeric_limits<double>::quiet_NaN();
        while (frame_stop_ > t_now_ && frame_stop_ <= target) {
            const double at = frame_stop_;
            if (has_roots()) {
                AdvanceResult res = step_to_rooted(at, at);
                if (res.outcome == AdvanceOutcome::Root)
                    return res;
            } else {
                step_to(at, at);
            }
            take_frame_stop(at);
        }
        if (t_now_ < target) {
            if (too_close(target)) {
                // Contract D2 (a), as the loop reaches a row that close to a
                // restart: where the integrator stands.
                refuse_an_output_inside_the_roundoff(impl_.model, t_now_, y_, target, rtol_, atol_,
                                                     atol_v_);
                t_now_ = target;
            } else {
                // CVODES never steps past a frame stop still ahead: it could
                // not be set on a later call.
                const double eff_stop =
                    frame_stop_ > t_now_ && frame_stop_ < stop ? frame_stop_ : stop;
                if (has_roots()) {
                    AdvanceResult res = step_to_rooted(tout, eff_stop);
                    if (res.outcome == AdvanceOutcome::Root)
                        return res;
                } else {
                    step_to(tout, eff_stop);
                }
            }
        }
        // S of the columns in a frame, read on the branches they were
        // integrated on, before the loop flips any.
        if (sens_.comoving.n_active > 0)
            sensitivities();
        return AdvanceResult{};
    }

    // The columns `s` are S. Every frame is left here, and the columns this
    // instant's crossing moves at one of their cases' c enter one, against f
    // on the branches just set.
    void restart(double t, const double *x, const double *s) override {
        double *y = N_VGetArrayPointer(y_);
        if (x != y)
            std::copy(x, x + n_, y);
        std::copy(y, y + n_, y_internal_.begin());
        pending_root_.active = false;
        restart_limit_.active = false;
        // A columns' start set for this point stays for it (issue #2377), and
        // so does a watch on one (issue #2407).
        if ((restart_limit_.cols_active || restart_limit_.cols_refusal) &&
            (restart_limit_.cols_t != t || !std::equal(y, y + n_, restart_limit_.cols_x.begin()))) {
            restart_limit_.cols_active = false;
            restart_limit_.cols_refusal = nullptr;
            restart_limit_.cols_species.clear();
        }
        data_.nonfinite_witness = {};
        if (s != nullptr && s != cols_.data())
            std::copy(s, s + cols_.size(), cols_.begin());
        ComovingFrames &frames = sens_.comoving;
        // As run() refuses a restart too soon after the crossing its frames
        // were entered at (kComovingMinStretch).
        if (frames.n_active > 0)
            impl_.comoving_check_age(sens_, t);
        leave_frames();
        hand_columns();
        const std::vector<Entry> entries = entries_at(t);
        if (std::any_of(entries.begin(), entries.end(),
                        [](const Entry &e) { return e.case_idx >= 0; })) {
            std::vector<double> f(static_cast<std::size_t>(n_));
            f_at(t, y, f);
            enter_frames(entries, f);
            frames.t_entry = t;
            frames.f_entry_after = f;
            frames.f_entry_instant = f;
        }
        reinit(t);
        t_now_ = t;
        t_internal_ = t;
        t_scanned_ = t;
        cvode_mid_step_ = false;
        read_at_ = std::numeric_limits<double>::quiet_NaN();
        if (has_roots()) {
            impl_.restore_nominal_params(sens_);
            roots_->eval_all_cvode(impl_.model, t, y, g_prev_.data());
        }
        plan_frame_stop(t);
    }

    bool too_close(double t) const override {
        return !stepped_ && (t <= t_restart_ || t - t_restart_ < near_output(t_restart_, t));
    }

    // The interpreted right-hand side at the nominal parameters, and the
    // columns' by the compiled sensitivity right-hand side, called as CVODES
    // calls it. Where the run has none, CVODES differences the flow inside
    // its own steps, and there is none to give. Given S, the columns' as a
    // restart at (t, x) with them would integrate them: a column that enters
    // a frame there, V = S + c·f, by the comoving right-hand side.
    bool flows(double t, const double *x, double *f, const double *s, double *fs) override {
        impl_.restore_nominal_params(sens_);
        impl_.model.compute_derivs(t, x, f);
        if (s == nullptr || fs == nullptr || data_.codegen_sens_fn == nullptr ||
            data_.codegen_param_values == nullptr)
            return false;
        CodegenSensUserDataForSO so_data;
        so_data.param_values = data_.codegen_param_values;
        so_data.plist = data_.codegen_plist;
        so_data.n_sens = data_.codegen_n_sens;
        const std::vector<Entry> entries = entries_at(t);
        std::vector<int> cases(static_cast<std::size_t>(nc_), -1);
        CodegenSensUserDataForSO so_comoving = so_data;
        so_comoving.plist = cases.data();
        std::vector<double> xs(x, x + n_);
        std::vector<double> tmp1(static_cast<std::size_t>(n_), 0.0);
        std::vector<double> tmp2(static_cast<std::size_t>(n_), 0.0);
        for (int c = 0; c < nc_; ++c) {
            const auto off = static_cast<std::size_t>(c) * static_cast<std::size_t>(n_);
            std::vector<double> sc(s + off, s + off + n_);
            const bool in_frame = c < static_cast<int>(entries.size()) &&
                                  entries[static_cast<std::size_t>(c)].case_idx >= 0;
            if (in_frame) {
                const Entry &e = entries[static_cast<std::size_t>(c)];
                for (int i = 0; i < n_; ++i)
                    if (!sens_.comoving.clock_row[static_cast<std::size_t>(i)])
                        sc[static_cast<std::size_t>(i)] += e.c * f[i];
                cases[static_cast<std::size_t>(c)] = e.case_idx;
            }
            const auto fn = in_frame ? data_.codegen_sens_comoving_fn : data_.codegen_sens_fn;
            if (fn(nc_, t, xs.data(), f, c, sc.data(), fs + off, in_frame ? &so_comoving : &so_data,
                   tmp1.data(), tmp2.data()) != 0)
                std::fill(fs + off, fs + off + n_, std::numeric_limits<double>::quiet_NaN());
        }
        return true;
    }

    void flows_with_scale(double t, const double *x, double *f, double *f_scale,
                          std::size_t *f_terms) override {
        impl_.restore_nominal_params(sens_);
        if (impl_.model.uses_rateof())
            impl_.model.refresh_rateof_derivs(t, x);
        impl_.model.compute_flux_split(t, x, nullptr, f, f_scale);
        for (int i = 0; i < n_; ++i) {
            const double af = std::fabs(f[i]);
            if (f_scale[i] > af) {
                f_terms[i] = 2;
            } else {
                f_scale[i] = af;
                f_terms[i] = af > 0.0 ? 1 : 0;
            }
        }
        if (roots_ != nullptr && !roots_->flow_scales.empty()) {
            auto &eval = impl_.model.evaluator();
            for (const auto &fs : roots_->flow_scales) {
                if (fs.species >= 0 && fs.species < n_ && fs.expr_id >= 0) {
                    const double s = std::fabs(eval.evaluate(fs.expr_id));
                    if (std::isfinite(s) && s > f_scale[fs.species]) {
                        f_scale[fs.species] = s;
                        if (s > std::fabs(f[fs.species]))
                            f_terms[fs.species] = 2;
                    }
                }
            }
        }
    }

    void set_restart_limit(double t, const double *x, const double *f_limit) override {
        restart_limit_.active = true;
        restart_limit_.t = t;
        restart_limit_.x.assign(x, x + n_);
        restart_limit_.f.assign(f_limit, f_limit + n_);
    }

    bool set_columns_start(double t, const double *x, const double *s, const double *fs,
                           std::exception_ptr refusal) override {
        // The right-hand side reads the start only where this restart limit
        // is wired in, with switch roots (step_to_rooted); elsewhere D8
        // refuses the run as before.
        if (data_.held_restart_limit != &restart_limit_)
            return false;
        const std::size_t m = static_cast<std::size_t>(n_) * static_cast<std::size_t>(nc_);
        restart_limit_.cols_active = true;
        restart_limit_.cols_t = t;
        restart_limit_.cols_x.assign(x, x + n_);
        restart_limit_.cols_s.assign(s, s + m);
        restart_limit_.cols_fs.assign(fs, fs + m);
        restart_limit_.cols_refusal = std::move(refusal);
        restart_limit_.cols_steps = 0;
        restart_limit_.cols_species.clear();
        return true;
    }

    bool watch_columns_start(double t, const double *x, const std::vector<int> &species,
                             std::exception_ptr refusal) override {
        if (data_.held_restart_limit != &restart_limit_)
            return false;
        HeldRestartLimit &r = restart_limit_;
        // A start set for this point (set_columns_start, or a watch for
        // another surface) keeps its own right-hand side and refusal.
        if (!((r.cols_active || r.cols_refusal) && r.cols_t == t &&
              std::equal(x, x + n_, r.cols_x.begin()))) {
            r.cols_active = false;
            r.cols_t = t;
            r.cols_x.assign(x, x + n_);
            r.cols_refusal = std::move(refusal);
            r.cols_steps = 0;
            r.cols_species.clear();
        }
        for (const int i : species)
            if (i >= 0 && i < n_ &&
                std::find(r.cols_species.begin(), r.cols_species.end(), i) == r.cols_species.end())
                r.cols_species.push_back(i);
        return true;
    }

    const HeldRestartLimit *restart_limit_ptr() const { return &restart_limit_; }

    // Issue #2377: columns started from inside the branch (set_columns_start)
    // that CVODES fails on, or moves only by steps too small to move its clock,
    // on its way from that start are not resolved at the tolerance. The run is
    // refused as it was before such a start.
    void refuse_an_unresolved_column_start() const {
        if (restart_limit_.cols_refusal)
            std::rethrow_exception(restart_limit_.cols_refusal);
    }

    // Issue #2377: after a step that moved the clock, at state `y`. A run that
    // has moved its state 2^-20 of its scale from a columns' start has left
    // it, and the start's refusal is dropped. One still short of that after
    // kColumnStartSteps steps is held at the start by the columns' singularity,
    // in steps that move the clock but not the state, and is refused as before
    // such a start. (Runs that leave take a few hundred steps at most.) Where
    // the start names the species of its surface (issue #2407), only they
    // count, at their own scale: a large species the surface does not read
    // would otherwise set a scale the run never moves by.
    static constexpr long kColumnStartSteps = 10000;
    void watch_the_column_start(const double *y) {
        HeldRestartLimit &r = restart_limit_;
        if (!r.cols_refusal)
            return;
        double scale = 1.0;
        double moved = 0.0;
        const auto look = [&](int i) {
            const auto u = static_cast<std::size_t>(i);
            scale = std::max(scale, std::fabs(r.cols_x[u]));
            moved = std::max(moved, std::fabs(y[i] - r.cols_x[u]));
        };
        if (r.cols_species.empty())
            for (int i = 0; i < n_; ++i)
                look(i);
        else
            for (const int i : r.cols_species)
                look(i);
        if (moved >= std::ldexp(scale, -20))
            r.cols_refusal = nullptr;
        else if (++r.cols_steps > kColumnStartSteps)
            refuse_an_unresolved_column_start();
    }

    // Whether column `column` is in a frame whose c is `rate`, as run()
    // matches a crossing to a frame (same_rate).
    bool frame_owns(int column, double rate) const override {
        const ComovingFrames &frames = sens_.comoving;
        if (!frames.enabled || column < 0 || column >= sens_.n_p)
            return false;
        const auto c = static_cast<std::size_t>(column);
        return c < frames.plist.size() && c < frames.c.size() && frames.plist[c] >= 0 &&
               same_rate(frames.c[c], rate);
    }

    // The right-hand sides read the parameters from the run's nominal point
    // (sync_sens_params): a slot set is a new nominal point, every copy of
    // which is set to the model's.
    void parameters_changed() override {
        const auto &params = impl_.model.parameters();
        const std::size_t np = params.size();
        for (std::size_t i = 0; i < np; ++i) {
            const double v = params[i].value;
            if (i < sens_.p.size())
                sens_.p[i] = v;
            if (i < sens_.p_nominal.size())
                sens_.p_nominal[i] = v;
            if (i < data_.params_nominal_snapshot.size())
                data_.params_nominal_snapshot[i] = v;
            if (data_.codegen_param_values != nullptr && i < codegen_param_buf_.size())
                codegen_param_buf_[i] = v;
        }
    }

    // The end of the run: S at time() in sens.yS, for the carried seed, and
    // every frame left.
    void finish() {
        if (sens_.comoving.n_active <= 0)
            return;
        sensitivities();
        leave_frames();
        hand_columns();
    }

  private:
    // A place the loop restarts at (see the constructor).
    struct Crossing {
        double t;
        const HeldInstant *instant; // null at a smooth pulse's stop alone
    };
    // The frame a parameter column enters: the case, and its c. No case: -1.
    struct Entry {
        int case_idx = -1;
        double c = 0.0;
    };

    // How fast flip `fl` moves in column `c`: 0 where the plan gives nothing.
    static double moves_of(const HeldFlip &fl, int c) {
        return fl.moves.empty() ? 0.0 : fl.moves[static_cast<std::size_t>(c)];
    }

    // Whether one of a parameter's case shifts is the rate `m` a crossing
    // moves at, as run() matches them (comoving_enter).
    static bool same_rate(double shift, double m) {
        return std::fabs(shift - m) <= 1e-9 * std::max(1.0, std::fabs(shift));
    }

    // f at (t, x) on the branches set now, as flows() reads it, so that S
    // read out of V and the jump the loop takes from flows() agree.
    void f_at(double t, const double *x, std::vector<double> &f) {
        f.resize(static_cast<std::size_t>(n_));
        impl_.restore_nominal_params(sens_);
        impl_.model.compute_derivs(t, x, f.data());
    }

    // cols += sign·c·f for each column in a frame, its clock rows left.
    void shift_frames(double *cols, const std::vector<double> &f, double sign) const {
        const ComovingFrames &frames = sens_.comoving;
        for (int c = 0; c < sens_.n_p; ++c) {
            if (frames.plist[static_cast<std::size_t>(c)] < 0)
                continue;
            const double shift = sign * frames.c[static_cast<std::size_t>(c)];
            double *col = cols + static_cast<std::size_t>(c) * static_cast<std::size_t>(n_);
            for (int i = 0; i < n_; ++i)
                if (!frames.clock_row[static_cast<std::size_t>(i)])
                    col[i] += shift * f[static_cast<std::size_t>(i)];
        }
    }

    // Every frame left: the columns are plain. cols_ holds S throughout.
    void leave_frames() {
        ComovingFrames &frames = sens_.comoving;
        if (!frames.enabled)
            return;
        std::fill(frames.plist.begin(), frames.plist.end(), -1);
        std::fill(frames.c.begin(), frames.c.end(), 0.0);
        frames.n_active = 0;
    }

    // CVODES' array gets cols_: S for a plain column.
    void hand_columns() {
        for (int c = 0; c < nc_; ++c)
            std::copy(cols_.begin() + static_cast<std::ptrdiff_t>(c) * n_,
                      cols_.begin() + static_cast<std::ptrdiff_t>(c + 1) * n_,
                      N_VGetArrayPointer(sens_.yS[c]));
    }

    // The columns that `entries` puts in a frame enter it against `f`, in
    // CVODES' array: V = S + c·f. cols_ keeps S.
    void enter_frames(const std::vector<Entry> &entries, const std::vector<double> &f) {
        ComovingFrames &frames = sens_.comoving;
        for (int c = 0; c < sens_.n_p && c < static_cast<int>(entries.size()); ++c) {
            const Entry &e = entries[static_cast<std::size_t>(c)];
            if (e.case_idx < 0)
                continue;
            frames.plist[static_cast<std::size_t>(c)] = e.case_idx;
            frames.c[static_cast<std::size_t>(c)] = e.c;
            ++frames.n_active;
        }
        std::vector<double *> cols(static_cast<std::size_t>(sens_.n_p));
        for (int c = 0; c < sens_.n_p; ++c)
            cols[static_cast<std::size_t>(c)] = N_VGetArrayPointer(sens_.yS[c]);
        for (int c = 0; c < sens_.n_p; ++c) {
            if (frames.plist[static_cast<std::size_t>(c)] < 0)
                continue;
            for (int i = 0; i < n_; ++i)
                if (!frames.clock_row[static_cast<std::size_t>(i)])
                    cols[static_cast<std::size_t>(c)][i] +=
                        frames.c[static_cast<std::size_t>(c)] * f[static_cast<std::size_t>(i)];
        }
    }

    // CVODES restarted at t on the state and CVODES' array as they stand.
    void reinit(double t) {
        CVodeClearStopTime(mem_);
        int flag = impl_.reinit_cvode(mem_, t, y_);
        if (flag != CV_SUCCESS)
            throw std::runtime_error("CVodeReInit failed at the held run's restart at t = " +
                                     std::to_string(t) + ": flag " + std::to_string(flag));
        flag = CVodeSensReInit(mem_, sens_.method, sens_.yS.arr);
        if (flag != CV_SUCCESS)
            throw std::runtime_error("CVodeSensReInit failed at the held run's restart at t = " +
                                     std::to_string(t) + ": flag " + std::to_string(flag));
        t_restart_ = t;
        stepped_ = false;
    }

    // The instant the loop restarts at, at exactly `t`; null where none is.
    const HeldInstant *instant_at(double t) const {
        auto it = std::lower_bound(crossings_.begin(), crossings_.end(), t,
                                   [](const Crossing &one, double at) { return one.t < at; });
        return it != crossings_.end() && it->t == t ? it->instant : nullptr;
    }

    // The frame each parameter column enters at a restart at `t`: at an
    // instant, the first of its parameter's cases whose c is the rate one of
    // the instant's crossings moves at in it, and which is not idle (a case
    // whose every power closes there with an exponent of 1 or more), as
    // run()'s comoving_enter picks it.
    std::vector<Entry> entries_at(double t) const {
        const ComovingFrames &frames = sens_.comoving;
        std::vector<Entry> out(static_cast<std::size_t>(sens_.n_p));
        const HeldInstant *in = frames.enabled ? instant_at(t) : nullptr;
        if (in == nullptr)
            return out;
        for (int c = 0; c < sens_.n_p; ++c) {
            const int param = sens_.plist[static_cast<std::size_t>(c)];
            for (const HeldFlip &fl : in->flips) {
                const double m = fl.in_rhs ? moves_of(fl, c) : 0.0;
                if (m == 0.0 || !std::isfinite(m))
                    continue;
                for (int k = 0; k < 64; ++k) {
                    double shift = 0.0;
                    const int case_idx =
                        impl_.codegen_comoving_case_fn(param, k, frames.param_values, &shift);
                    if (case_idx < 0)
                        break;
                    if (!same_rate(shift, m))
                        continue;
                    const int doing =
                        impl_.codegen_comoving_approach_fn != nullptr
                            ? impl_.codegen_comoving_approach_fn(case_idx, frames.param_values)
                            : 0;
                    if ((doing & kComovingIdle) != 0)
                        continue;
                    out[static_cast<std::size_t>(c)] = {case_idx, shift};
                    break;
                }
                if (out[static_cast<std::size_t>(c)].case_idx >= 0)
                    break;
            }
        }
        return out;
    }

    // Every frame's column moves the crossings of `in` at its frame's own c:
    // the frames run on to it (run()'s comoving_frames_own_next).
    bool frames_own(const HeldInstant &in) const {
        const ComovingFrames &frames = sens_.comoving;
        for (int c = 0; c < sens_.n_p; ++c) {
            if (frames.plist[static_cast<std::size_t>(c)] < 0)
                continue;
            bool owns = false;
            for (const HeldFlip &fl : in.flips)
                owns = owns || (fl.in_rhs &&
                                same_rate(frames.c[static_cast<std::size_t>(c)], moves_of(fl, c)));
            if (!owns)
                return false;
        }
        return true;
    }

    // The frame each parameter column enters ahead of the crossings of `in`:
    // one of its parameter's cases whose c is the rate it moves one of them
    // at, approached through a singular power (run()'s comoving_enter_ahead).
    // With `frames_end` false, a column already in that frame stays in it and
    // is not counted.
    std::vector<Entry> ahead_of(const HeldInstant &in, bool frames_end) const {
        const ComovingFrames &frames = sens_.comoving;
        std::vector<Entry> out(static_cast<std::size_t>(sens_.n_p));
        if (impl_.codegen_comoving_approach_fn == nullptr)
            return out;
        for (int c = 0; c < sens_.n_p; ++c) {
            const int param = sens_.plist[static_cast<std::size_t>(c)];
            bool settled = false;
            for (const HeldFlip &fl : in.flips) {
                const double m = fl.in_rhs ? moves_of(fl, c) : 0.0;
                if (m == 0.0 || !std::isfinite(m))
                    continue;
                for (int k = 0; k < 64 && !settled; ++k) {
                    double shift = 0.0;
                    const int case_idx =
                        impl_.codegen_comoving_case_fn(param, k, frames.param_values, &shift);
                    if (case_idx < 0)
                        break;
                    if ((impl_.codegen_comoving_approach_fn(case_idx, frames.param_values) &
                         kComovingApproached) == 0 ||
                        !same_rate(shift, m))
                        continue;
                    settled = true;
                    if (!frames_end && frames.plist[static_cast<std::size_t>(c)] == case_idx)
                        break; // in that frame, and staying in it
                    out[static_cast<std::size_t>(c)] = {case_idx, shift};
                }
                if (settled)
                    break;
            }
        }
        return out;
    }

    // After a restart at `from` (run()'s comoving_ask): the stop the frames
    // need on the stretch to the next crossing, a sixteenth of it short of
    // that crossing. There every frame is left where the crossing is not
    // every frame's own, and a column enters ahead of the crossing where its
    // approach is singular and nothing else lies between.
    void plan_frame_stop(double from) {
        frame_stop_ = std::numeric_limits<double>::quiet_NaN();
        frame_ahead_ = nullptr;
        const ComovingFrames &frames = sens_.comoving;
        if (!frames.enabled || sens_.n_p <= 0)
            return;
        auto next = std::find_if(crossings_.begin(), crossings_.end(), [from](const Crossing &c) {
            return c.t > from && !one_switch_instant(c.t, from);
        });
        if (next == crossings_.end())
            return; // the frames run to the end
        const double to = next->t;
        const bool clear = next->instant != nullptr;
        const bool leave = frames.n_active > 0 && !(clear && frames_own(*next->instant));
        bool ahead = false;
        if (clear) {
            const std::vector<Entry> want = ahead_of(*next->instant, leave);
            ahead = std::any_of(want.begin(), want.end(),
                                [](const Entry &e) { return e.case_idx >= 0; });
        }
        if (ahead && to - from < kComovingMinStretch * std::numeric_limits<double>::epsilon() *
                                     std::max(std::fabs(to), 1.0)) {
            std::ostringstream msg;
            msg << "Forward sensitivity: the run restarts at t=" << std::setprecision(17) << from
                << ", " << (to - from)
                << " before a switch time a requested parameter moves, which a rate "
                   "law approaches as a power. A sensitivity column cannot be carried "
                   "that close to such an edge: its forcing is unbounded there. "
                   "Separate the two times, or drop the parameters that move "
                   "the window from sensitivity_params.";
            throw SensitivityRefusedForParameters(msg.str());
        }
        if (!leave && !ahead)
            return;
        const double at = to - kComovingEntryFraction * (to - from);
        if (!(at > from) || one_switch_instant(at, from) || one_switch_instant(at, to))
            return; // no room for a stop: the frames run on to the crossing
        frame_stop_ = at;
        frame_ahead_ = ahead ? next->instant : nullptr;
    }

    // The frames' stop at `at`, reached: every frame left, and the columns
    // that enter ahead of the next crossing entered, against f here, where
    // nothing flips. CVODES restarts on them.
    void take_frame_stop(double at) {
        frame_stop_ = std::numeric_limits<double>::quiet_NaN();
        const HeldInstant *ahead = frame_ahead_;
        frame_ahead_ = nullptr;
        sensitivities(); // S, into cols_
        if (sens_.comoving.n_active > 0)
            impl_.comoving_check_age(sens_, at);
        leave_frames();
        hand_columns();
        if (ahead != nullptr) {
            std::vector<double> f;
            f_at(at, state(), f);
            enter_frames(ahead_of(*ahead, true), f);
        }
        reinit(at);
        std::copy(state(), state() + n_, y_internal_.begin());
        t_internal_ = at;
        t_scanned_ = at;
        cvode_mid_step_ = false;
        read_at_ = std::numeric_limits<double>::quiet_NaN();
        if (has_roots()) {
            impl_.restore_nominal_params(sens_);
            roots_->eval_all_cvode(impl_.model, at, state(), g_prev_.data());
        }
    }

    bool has_roots() const { return roots_ != nullptr && roots_->n_cvode_roots > 0; }

    // Reads plain sensitivity columns S at time `t_at` (with state `x_at`) from
    // CVODES's current step interpolant into `out_s` (length n_ * nc_).
    void read_cols_at(double t_at, const double *x_at, std::vector<double> &out_s) {
        int flag = CVodeGetSensDky(mem_, static_cast<sunrealtype>(t_at), 0, sens_.yS.arr);
        if (flag != CV_SUCCESS) {
            sunrealtype t_s = 0.0;
            flag = CVodeGetSens(mem_, &t_s, sens_.yS.arr);
        }
        if (flag != CV_SUCCESS) {
            std::ostringstream msg;
            msg << "CVODES could not read the sensitivities at t=" << std::setprecision(17) << t_at
                << ", flag " << flag << ": its interpolation does not reach that time.";
            throw std::runtime_error(msg.str());
        }
        out_s.resize(static_cast<std::size_t>(n_) * static_cast<std::size_t>(nc_));
        for (int c = 0; c < nc_; ++c) {
            const double *col = N_VGetArrayPointer(sens_.yS[c]);
            std::copy(col, col + n_, out_s.begin() + static_cast<std::ptrdiff_t>(c) * n_);
        }
        if (sens_.comoving.n_active > 0) {
            f_at(t_at, x_at, f_scratch_);
            shift_frames(out_s.data(), f_scratch_, -1.0);
        }
    }

    // As CvodesIntegrator::reached_where_it_stands, with the columns there.
    bool reached_where_it_stands(double target, double horizon) {
        if (!(horizon - t_internal_ < near_output(t_internal_, horizon)))
            return false;
        std::copy(y_internal_.begin(), y_internal_.end(), N_VGetArrayPointer(y_));
        refuse_an_output_inside_the_roundoff(impl_.model, t_internal_, y_, target, rtol_, atol_,
                                             atol_v_);
        read_cols_at(t_internal_, y_internal_.data(), cols_);
        t_now_ = target;
        read_at_ = target;
        return true;
    }

    // Reinitializes CVODES cleanly at (t_internal_, y_internal_) when resuming
    // past a filtered or non-restarting CV_ROOT_RETURN, preserving comoving frames.
    void reinit_mid_step(double t_at) {
        double *y = N_VGetArrayPointer(y_);
        std::copy(y_internal_.begin(), y_internal_.end(), y);
        if (CVodeGetSensDky(mem_, static_cast<sunrealtype>(t_at), 0, sens_.yS.arr) != CV_SUCCESS) {
            sunrealtype t_s = 0.0;
            CVodeGetSens(mem_, &t_s, sens_.yS.arr);
        }
        reinit(t_at);
        t_internal_ = t_at;
        t_scanned_ = t_at;
        cvode_mid_step_ = false;
        impl_.restore_nominal_params(sens_);
        roots_->eval_all_cvode(impl_.model, t_at, y, g_prev_.data());
    }

    bool eval_dky_roots(double t_at, std::vector<double> &out) {
        if (CVodeGetDky(mem_, static_cast<sunrealtype>(t_at), 0, dky_tmp_) != CV_SUCCESS)
            return false;
        impl_.restore_nominal_params(sens_);
        roots_->eval_all_cvode(impl_.model, t_at, N_VGetArrayPointer(dky_tmp_), out.data());
        return true;
    }

    double bisect_sign(int j, double lo, double hi, double g_lo, double root_tol) {
        const auto uj = static_cast<std::size_t>(j);
        for (int iter = 0; iter < 100 && hi - lo > root_tol; ++iter) {
            const double mid = 0.5 * (lo + hi);
            if (!(mid > lo && mid < hi))
                break;
            if (!eval_dky_roots(mid, g_tmp_))
                break;
            const double gm = g_tmp_[uj];
            if (!std::isfinite(gm))
                break;
            if (gm == 0.0 || (gm > 0.0) != (g_lo > 0.0)) {
                hi = mid;
            } else {
                lo = mid;
                g_lo = gm;
            }
        }
        return hi;
    }

    double bisect_parked_exit(int j, double lo, double hi, double root_tol) {
        const auto uj = static_cast<std::size_t>(j);
        for (int iter = 0; iter < 100 && hi - lo > root_tol; ++iter) {
            const double mid = 0.5 * (lo + hi);
            if (!(mid > lo && mid < hi))
                break;
            if (!eval_dky_roots(mid, g_tmp_))
                break;
            if (roots_->is_wrong_side(j, g_tmp_[uj])) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        return hi;
    }

    // D14 step screen + parked-exit detector + near-miss grazing detector
    // (for jumping surfaces with sensitivity columns, issue #2055 Part 2).
    void screen_step(double t_a, double t_b, double root_tol, bool include_right_endpoint,
                     double &t_best, std::vector<RootHit> &best_hits) {
        t_best = std::numeric_limits<double>::infinity();
        best_hits.clear();
        const int m = roots_->n_cvode_roots;
        const int n_pts = held::kHeldScreenPoints;

        t_pts_buf_.clear();
        t_pts_buf_.push_back(t_a);
        for (int p = 1; p <= n_pts; ++p) {
            const double frac = static_cast<double>(p) / static_cast<double>(n_pts + 1);
            const double tp = t_a + frac * (t_b - t_a);
            if (tp > t_pts_buf_.back() && tp < t_b)
                t_pts_buf_.push_back(tp);
        }
        t_pts_buf_.push_back(t_b);
        const int n_total = static_cast<int>(t_pts_buf_.size());
        const int n_int = n_total - 2;
        const auto um = static_cast<std::size_t>(m);
        g_pts_buf_.assign(static_cast<std::size_t>(n_total) * um,
                          std::numeric_limits<double>::quiet_NaN());
        std::copy(g_prev_.begin(), g_prev_.end(), g_pts_buf_.begin());
        std::copy(g_cur_.begin(), g_cur_.end(),
                  g_pts_buf_.begin() + static_cast<std::ptrdiff_t>((n_total - 1) * m));
        for (int p = 1; p <= n_int; ++p) {
            if (eval_dky_roots(t_pts_buf_[static_cast<std::size_t>(p)], g_tmp_)) {
                std::copy(g_tmp_.begin(), g_tmp_.end(),
                          g_pts_buf_.begin() + static_cast<std::ptrdiff_t>(p * m));
            }
        }
        auto g_at = [&](int p, std::size_t uj) -> double {
            return g_pts_buf_[static_cast<std::size_t>(p) * um + uj];
        };

        struct Cand {
            double t;
            int surface;
            int boundary;
            int direction;
            bool parked_exit;
            bool grazing_near_miss;
            int event_idx;
        };
        std::vector<Cand> cands;
        const double inv_phi = 0.6180339887498949;
        const int p_end = include_right_endpoint ? (n_int + 1) : n_int;

        auto check_near_miss_graze = [&](int surf, int bnd, double t_min, double g_min) {
            if (surf < 0 || bnd != 0)
                return;
            const HeldRoot &root = roots_->plan->roots[static_cast<std::size_t>(surf)];
            if (!root.has_jump || !root.reads_state)
                return;
            if (CVodeGetDky(mem_, static_cast<sunrealtype>(t_min), 0, dky_tmp_) != CV_SUCCESS)
                return;
            const double *x_min = N_VGetArrayPointer(dky_tmp_);
            impl_.restore_nominal_params(sens_);
            std::vector<int> sp;
            std::vector<double> gx;
            double gt = 0.0;
            held_eval_root_grad(impl_.model, roots_, surf, t_min, x_min, sp, gx, gt);
            const double tol_g = held_root_tol_g(root, rtol_, atol_, atol_v_, x_min, sp, gx);
            if (!(tol_g > 0.0) || std::fabs(g_min) > held::kHeldRestBand * tol_g)
                return;
            std::vector<double> f_min(static_cast<std::size_t>(n_), 0.0);
            impl_.model.compute_derivs(t_min, x_min, f_min.data());
            crossing::Sum gd_sum;
            gd_sum.value = gt;
            gd_sum.scale = std::fabs(gt);
            if (gt != 0.0)
                ++gd_sum.terms;
            for (std::size_t k = 0; k < sp.size(); ++k) {
                const double term = gx[k] * f_min[static_cast<std::size_t>(sp[k])];
                gd_sum.value += term;
                gd_sum.scale += std::fabs(term);
                if (term != 0.0)
                    ++gd_sum.terms;
            }
            if (!std::isfinite(gd_sum.value))
                return;
            if (crossing::zero_to_within_rounding(gd_sum)) {
                cands.push_back(Cand{t_min, surf, bnd, 0, false, true, -1});
                return;
            }
            const double gd_min = gd_sum.value;
            const double sigma_t = tol_g / std::fabs(gd_min);
            const double step_cap = std::max(root_tol, 0.1 * (t_b - t_a));
            const double dt_probe =
                std::min(step_cap, std::max(root_tol, held::kHeldRestBand * sigma_t));
            auto gdot_shifted = [&](double dir) -> double {
                const double tp = t_min + dir * dt_probe;
                std::vector<double> xp(static_cast<std::size_t>(n_));
                for (int i = 0; i < n_; ++i)
                    xp[static_cast<std::size_t>(i)] =
                        x_min[i] + dir * dt_probe * f_min[static_cast<std::size_t>(i)];
                std::vector<double> fp(static_cast<std::size_t>(n_), 0.0);
                impl_.model.compute_derivs(tp, xp.data(), fp.data());
                std::vector<int> spp;
                std::vector<double> gxp;
                double gtp = 0.0;
                held_eval_root_grad(impl_.model, roots_, surf, tp, xp.data(), spp, gxp, gtp);
                double gd = gtp;
                for (std::size_t k = 0; k < spp.size(); ++k)
                    gd += gxp[k] * fp[static_cast<std::size_t>(spp[k])];
                return gd;
            };
            const double gd_l = gdot_shifted(-1.0);
            const double gd_r = gdot_shifted(+1.0);
            if (std::isfinite(gd_l) && std::isfinite(gd_r) &&
                (gd_l * gd_r <= 0.0 ||
                 std::fabs(gd_min) <= 0.5 * std::max(std::fabs(gd_l), std::fabs(gd_r)))) {
                cands.push_back(Cand{t_min, surf, bnd, 0, false, true, -1});
            }
        };

        for (int j = 0; j < m; ++j) {
            const auto uj = static_cast<std::size_t>(j);
            const double g0 = g_at(0, uj);
            if (!std::isfinite(g0))
                continue;

            if (g0 == 0.0) {
                for (int p = 1; p <= n_int + 1; ++p) {
                    const double gp = g_at(p, uj);
                    if (roots_->is_wrong_side(j, gp)) {
                        double t_loc =
                            bisect_parked_exit(j, t_pts_buf_[static_cast<std::size_t>(p - 1)],
                                               t_pts_buf_[static_cast<std::size_t>(p)], root_tol);
                        if (t_loc <= t_a && t_b > t_a)
                            t_loc = std::nextafter(t_a, t_b);
                        int surf = -1, bnd = 0;
                        roots_->decode_cvode_slot(j, surf, bnd);
                        const int ev_idx = roots_->decode_event_idx(j);
                        if (surf >= 0 || ev_idx >= 0) {
                            cands.push_back(Cand{t_loc, surf, bnd, gp > 0.0 ? +1 : -1,
                                                 surf >= 0 && bnd == 0, false, ev_idx});
                        }
                        break;
                    }
                }
                continue;
            }

            if (roots_->is_wrong_side(j, g0)) {
                bool further = false;
                const int p =
                    roots_->first_exit(j, n_int + 1, !include_right_endpoint, g_at, further);
                if (p > 0) {
                    const double lo = t_pts_buf_[static_cast<std::size_t>(p - 1)];
                    const double hi = t_pts_buf_[static_cast<std::size_t>(p)];
                    const double g_lo = g_at(p - 1, uj);
                    double t_loc = further ? hi : bisect_sign(j, lo, hi, g_lo, root_tol);
                    if (t_loc <= t_a && t_b > t_a)
                        t_loc = std::nextafter(t_a, t_b);
                    int surf = -1, bnd = 0;
                    roots_->decode_cvode_slot(j, surf, bnd);
                    const int dir =
                        further ? (g_at(p, uj) > 0.0 ? +1 : -1) : (g_lo > 0.0 ? -1 : +1);
                    cands.push_back(Cand{t_loc, surf, bnd, dir, further && bnd == 0, false,
                                         roots_->decode_event_idx(j)});
                }
                continue;
            }

            const double s0 = g0 > 0.0 ? 1.0 : -1.0;
            if (!roots_->is_crossing_root(j, -s0))
                continue;
            bool found = false;
            int min_p = -1;
            double min_abs = std::numeric_limits<double>::infinity();

            for (int p = 1; p <= p_end; ++p) {
                const double gp = g_at(p, uj);
                if (!std::isfinite(gp))
                    continue;
                if (gp * s0 <= 0.0) {
                    const double g_lo = g_at(p - 1, uj);
                    double t_loc =
                        bisect_sign(j, t_pts_buf_[static_cast<std::size_t>(p - 1)],
                                    t_pts_buf_[static_cast<std::size_t>(p)], g_lo, root_tol);
                    if (t_loc <= t_a && t_b > t_a)
                        t_loc = std::nextafter(t_a, t_b);
                    int surf = -1, bnd = 0;
                    roots_->decode_cvode_slot(j, surf, bnd);
                    const int ev_idx = roots_->decode_event_idx(j);
                    if (surf >= 0 || ev_idx >= 0) {
                        cands.push_back(
                            Cand{t_loc, surf, bnd, s0 > 0.0 ? -1 : +1, false, false, ev_idx});
                    }
                    found = true;
                    break;
                }
                if (p <= n_int) {
                    const double ag = std::fabs(gp);
                    if (ag < min_abs) {
                        min_abs = ag;
                        min_p = p;
                    }
                }
            }

            if (!found && min_p >= 1) {
                const double g_left = g_at(min_p - 1, uj);
                const double g_right = g_at(min_p + 1, uj);
                if (std::isfinite(g_left) && std::isfinite(g_right) && g_left * s0 > 0.0 &&
                    g_right * s0 > 0.0 &&
                    min_abs < std::min(std::fabs(g_left), std::fabs(g_right))) {
                    double a = t_pts_buf_[static_cast<std::size_t>(min_p - 1)];
                    double b = t_pts_buf_[static_cast<std::size_t>(min_p + 1)];
                    double c = b - inv_phi * (b - a);
                    double d = a + inv_phi * (b - a);
                    auto eval_scaled = [&](double t_probe) {
                        if (eval_dky_roots(t_probe, g_tmp_) && std::isfinite(g_tmp_[uj]))
                            return g_tmp_[uj] * s0;
                        return std::numeric_limits<double>::infinity();
                    };
                    double fc = eval_scaled(c);
                    double fd = eval_scaled(d);
                    bool golden_crossed = false;
                    for (int it = 0; it < held::kHeldScreenGolden; ++it) {
                        if (fc <= 0.0 || fd <= 0.0) {
                            const double t_cross = fc <= 0.0 ? c : d;
                            double t_loc = bisect_sign(j, a, t_cross, g_left, root_tol);
                            if (t_loc <= t_a && t_b > t_a)
                                t_loc = std::nextafter(t_a, t_b);
                            int surf = -1, bnd = 0;
                            roots_->decode_cvode_slot(j, surf, bnd);
                            const int ev_idx = roots_->decode_event_idx(j);
                            if (surf >= 0 || ev_idx >= 0) {
                                cands.push_back(Cand{t_loc, surf, bnd, s0 > 0.0 ? -1 : +1, false,
                                                     false, ev_idx});
                            }
                            golden_crossed = true;
                            break;
                        }
                        if (fc < fd) {
                            b = d;
                            d = c;
                            fd = fc;
                            c = b - inv_phi * (b - a);
                            fc = eval_scaled(c);
                        } else {
                            a = c;
                            c = d;
                            fc = fd;
                            d = a + inv_phi * (b - a);
                            fd = eval_scaled(d);
                        }
                    }
                    if (!golden_crossed) {
                        const double t_min = 0.5 * (a + b);
                        const double g_min = std::min(fc, fd);
                        int surf = -1, bnd = 0;
                        roots_->decode_cvode_slot(j, surf, bnd);
                        check_near_miss_graze(surf, bnd, t_min, g_min);
                    }
                }
            }
            if (!found) {
                const double g_end = g_at(n_int + 1, uj);
                if (std::isfinite(g_end) && g_end * s0 > 0.0 && std::fabs(g_end) < std::fabs(g0)) {
                    int surf = -1, bnd = 0;
                    roots_->decode_cvode_slot(j, surf, bnd);
                    check_near_miss_graze(surf, bnd, t_b, g_end);
                }
            }
        }

        if (cands.empty())
            return;
        for (const Cand &c : cands)
            if (c.t < t_best)
                t_best = c.t;
        for (const Cand &c : cands) {
            if (c.t <= t_best + root_tol)
                best_hits.push_back(RootHit{c.surface, c.boundary, c.direction, c.parked_exit,
                                            c.grazing_near_miss, c.event_idx});
        }
    }

    // Stops at `t`, an output row's time inside the last step, with the state that step gives
    // there; the columns are read off it when they are asked for.
    AdvanceResult read_off_last_step(double t) {
        if (CVodeGetDky(mem_, static_cast<sunrealtype>(t), 0, y_) != CV_SUCCESS)
            std::copy(y_internal_.begin(), y_internal_.end(), N_VGetArrayPointer(y_));
        t_now_ = t;
        read_at_ = std::numeric_limits<double>::quiet_NaN();
        return AdvanceResult{};
    }

    // Rooted stepping with CVODES sensitivities (issue #2055 Part 2): mirrors
    // CvodesIntegrator::advance's rooted path while interpolating BOTH state
    // and sensitivity columns at every located root and intermediate output row.
    AdvanceResult step_to_rooted(double tout, double stop) {
        const double target = std::min(tout, stop);
        double *y_ptr = N_VGetArrayPointer(y_);

        if (pending_root_.active) {
            if (pending_root_.t <= target) {
                std::copy(pending_root_.y.begin(), pending_root_.y.end(), y_ptr);
                cols_ = pending_root_.s;
                t_now_ = pending_root_.t;
                read_at_ = t_now_;
                t_scanned_ = t_now_;
                impl_.restore_nominal_params(sens_);
                roots_->eval_all_cvode(impl_.model, t_now_, y_ptr, g_prev_.data());
                AdvanceResult out = std::move(pending_root_.result);
                pending_root_.active = false;
                return out;
            }
            return read_off_last_step(target);
        }

        const int m = roots_->n_cvode_roots;
        const double eps = std::numeric_limits<double>::epsilon();

        auto deliver_root = [&](double t_hit, std::vector<RootHit> hits, double root_tol,
                                const double *y_known) -> AdvanceResult {
            std::vector<double> y_hit(static_cast<std::size_t>(n_), 0.0);
            if (y_known != nullptr) {
                std::copy(y_known, y_known + n_, y_hit.begin());
            } else if (CVodeGetDky(mem_, static_cast<sunrealtype>(t_hit), 0, dky_tmp_) ==
                       CV_SUCCESS) {
                const double *yh = N_VGetArrayPointer(dky_tmp_);
                std::copy(yh, yh + n_, y_hit.begin());
            } else {
                std::copy(y_internal_.begin(), y_internal_.end(), y_hit.begin());
            }
            std::vector<double> s_hit;
            read_cols_at(t_hit, y_hit.data(), s_hit);
            stepped_ = true;
            if (t_hit <= target) {
                std::copy(y_hit.begin(), y_hit.end(), y_ptr);
                cols_ = std::move(s_hit);
                t_now_ = t_hit;
                read_at_ = t_hit;
                t_scanned_ = t_hit;
                impl_.restore_nominal_params(sens_);
                roots_->eval_all_cvode(impl_.model, t_hit, y_ptr, g_prev_.data());
                return AdvanceResult{AdvanceOutcome::Root, std::move(hits), root_tol};
            }
            pending_root_.active = true;
            pending_root_.t = t_hit;
            pending_root_.y = std::move(y_hit);
            pending_root_.s = std::move(s_hit);
            pending_root_.result = AdvanceResult{AdvanceOutcome::Root, std::move(hits), root_tol};
            return read_off_last_step(target);
        };

        if (stepped_ && t_scanned_ < t_internal_) {
            sunrealtype h_s = 0.0;
            CVodeGetLastStep(mem_, &h_s);
            const double h_last = std::fabs(static_cast<double>(h_s));
            const double root_tol =
                held::kHeldRootTolUlps * eps * (std::fabs(t_internal_) + h_last);
            impl_.restore_nominal_params(sens_);
            roots_->eval_all_cvode(impl_.model, t_internal_, y_internal_.data(), g_cur_.data());
            double t_hit = std::numeric_limits<double>::infinity();
            std::vector<RootHit> hits;
            screen_step(t_scanned_, t_internal_, root_tol, /*include_right_endpoint=*/true, t_hit,
                        hits);
            if (std::isfinite(t_hit) && !hits.empty()) {
                return deliver_root(t_hit, std::move(hits), root_tol, nullptr);
            }
            // The branch was kept at the last root, so the flow there leads back to
            // its own side, and yet the rest of the step ends across: the step
            // went over by its own error. It is taken again from the root, or the
            // run would stay on the wrong side, where no step looks for a crossing.
            if (roots_->goes_on_across(g_prev_, g_cur_)) {
                if (target - t_now_ < near_output(t_now_, target)) {
                    t_now_ = target;
                    read_at_ = std::numeric_limits<double>::quiet_NaN();
                    return AdvanceResult{};
                }
                restart(t_now_, y_ptr, sensitivities());
            } else {
                g_prev_ = g_cur_;
                t_scanned_ = t_internal_;
            }
        }

        if (stepped_ && t_internal_ >= target) {
            if (target == t_internal_) {
                std::copy(y_internal_.begin(), y_internal_.end(), y_ptr);
            } else if (CVodeGetDky(mem_, static_cast<sunrealtype>(target), 0, y_) != CV_SUCCESS) {
                std::copy(y_internal_.begin(), y_internal_.end(), y_ptr);
            }
            t_now_ = target;
            read_at_ = std::numeric_limits<double>::quiet_NaN();
            return AdvanceResult{};
        }

        const double cv_tout = std::max(target, std::isfinite(stop) ? stop : t_end_);
        if (cvode_mid_step_) {
            if (reached_where_it_stands(target, cv_tout))
                return AdvanceResult{};
            reinit_mid_step(t_internal_);
        }

        int flag = std::isfinite(stop) ? CVodeSetStopTime(mem_, stop) : CVodeClearStopTime(mem_);
        if (flag != CV_SUCCESS)
            throw std::runtime_error("CVODES would not take the held run's stop time t = " +
                                     std::to_string(stop) + ": flag " + std::to_string(flag));

        const bool ladder = !(t_now_ < last_moving_instant_);
        int stagnant_steps = 0;
        double t_prev_step = t_internal_;
        while (true) {
            if (budget_.active())
                budget_.check();
            while (rung_ < rungs_.size() && rungs_[rung_] <= t_internal_ + 1e-15)
                ++rung_;
            const double first_tout = held_first_step_target(mem_, impl_.model, y_, target, cv_tout,
                                                             rtol_, atol_, atol_v_);
            sunrealtype t_ret = 0.0;
            flag = CVode(mem_, first_tout, y_, &t_ret, CV_ONE_STEP);
            if (flag >= 0)
                refuse_a_clock_past_the_doubles(mem_);
            if (flag < 0) {
                if (data_.nonfinite_witness.captured && branches_ != nullptr) {
                    impl_.restore_nominal_params(sens_);
                    maybe_refuse_d8_branch(impl_.model, roots_, *branches_,
                                           data_.nonfinite_witness.t,
                                           data_.nonfinite_witness.y.data());
                }
                rethrow_pending_callback_error(data_);
                refuse_an_unresolved_column_start();
                sunrealtype t_int = t_now_;
                CVodeGetCurrentTime(mem_, &t_int);
                throw SolverFailure(
                    cvode_failure_message(target, flag, data_, static_cast<double>(t_int)),
                    cvode_failure_flag(flag, data_));
            }

            sunrealtype tn_s = 0.0;
            sunrealtype h_s = 0.0;
            CVodeGetCurrentTime(mem_, &tn_s);
            CVodeGetLastStep(mem_, &h_s);
            const double t_b = static_cast<double>(tn_s);
            const double h_last = std::fabs(static_cast<double>(h_s));
            if (flag != CV_ROOT_RETURN && flag != CV_TSTOP_RETURN && !(t_b > t_prev_step)) {
                refuse_an_unresolved_column_start();
                if (++stagnant_steps >= max_steps_) {
                    throw SolverFailure(
                        "CVODE stalled at t = " + std::to_string(t_b) +
                            ": step size collapsed below double precision (t + h == t) for " +
                            std::to_string(stagnant_steps) + " consecutive steps.",
                        "stalled");
                }
            } else {
                stagnant_steps = 0;
                t_prev_step = t_b;
                watch_the_column_start(y_ptr);
            }
            const double t_a = std::max(t_scanned_, std::max(t_restart_, t_b - h_last));
            const double root_tol = held::kHeldRootTolUlps * eps * (std::fabs(t_b) + h_last);

            t_internal_ = t_b;
            cvode_mid_step_ = (flag == CV_ROOT_RETURN);
            if (flag == CV_ROOT_RETURN) {
                if (CVodeGetDky(mem_, static_cast<sunrealtype>(t_b), 0, dky_tmp_) == CV_SUCCESS) {
                    const double *yb = N_VGetArrayPointer(dky_tmp_);
                    std::copy(yb, yb + n_, y_internal_.begin());
                } else {
                    std::copy(y_ptr, y_ptr + n_, y_internal_.begin());
                }
            } else {
                std::copy(y_ptr, y_ptr + n_, y_internal_.begin());
                if (ladder && rung_ < rungs_.size()) {
                    bool crossed = false;
                    while (rung_ < rungs_.size() && rungs_[rung_] <= t_b + 1e-15) {
                        ++rung_;
                        crossed = true;
                    }
                    sunrealtype t_tmp = 0.0;
                    if (crossed && CVodeGetSens(mem_, &t_tmp, sens_.yS.arr) == CV_SUCCESS)
                        impl_.refresh_sens_error_floor(mem_, t_b, y_, data_, sens_, n_);
                }
            }

            const double t_screen_end = (flag == CV_ROOT_RETURN) ? static_cast<double>(t_ret) : t_b;
            impl_.restore_nominal_params(sens_);
            if (flag == CV_ROOT_RETURN) {
                roots_->eval_all_cvode(impl_.model, t_screen_end, y_ptr, g_cur_.data());
            } else {
                roots_->eval_all_cvode(impl_.model, t_b, y_internal_.data(), g_cur_.data());
            }

            double t_screen_hit = std::numeric_limits<double>::infinity();
            std::vector<RootHit> screen_hits;
            if (t_screen_end > t_a) {
                screen_step(t_a, t_screen_end, root_tol, /*include_right_endpoint=*/false,
                            t_screen_hit, screen_hits);
            }

            const bool cvode_root = (flag == CV_ROOT_RETURN);
            const double t_cvode = static_cast<double>(t_ret);
            std::vector<RootHit> cvode_hits;
            if (cvode_root) {
                CVodeGetRootInfo(mem_, rootsfound_.data());
                for (int j = 0; j < m; ++j) {
                    const int dir = rootsfound_[static_cast<std::size_t>(j)];
                    if (dir == 0)
                        continue;
                    if (!roots_->is_crossing_root(j, static_cast<double>(dir)))
                        continue;
                    int surf = -1, bnd = 0;
                    roots_->decode_cvode_slot(j, surf, bnd);
                    const int ev_idx = roots_->decode_event_idx(j);
                    if (surf >= 0 || ev_idx >= 0) {
                        cvode_hits.push_back(RootHit{surf, bnd, dir, false, false, ev_idx});
                    }
                }
            }
            const bool has_cvode_hit = !cvode_hits.empty();
            const bool screen_earlier = std::isfinite(t_screen_hit) &&
                                        (!has_cvode_hit || t_screen_hit < t_cvode - root_tol);

            if (screen_earlier || has_cvode_hit) {
                if (screen_earlier) {
                    return deliver_root(t_screen_hit, std::move(screen_hits), root_tol, nullptr);
                }
                // Merge any coincident screen hits (parked exits, D14 interior
                // crossings, near-miss grazes) within [t_cvode - root_tol, t_cvode + root_tol].
                if (std::isfinite(t_screen_hit) && t_screen_hit <= t_cvode + root_tol) {
                    for (const RootHit &sh : screen_hits) {
                        bool dup = false;
                        for (const RootHit &ch : cvode_hits) {
                            if (ch.surface == sh.surface && ch.boundary == sh.boundary &&
                                ch.event_idx == sh.event_idx) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup)
                            cvode_hits.push_back(sh);
                    }
                }
                const double t_hi = std::min(t_b, t_cvode + root_tol);
                if (t_hi > t_cvode && eval_dky_roots(t_hi, g_tmp_)) {
                    for (int j = 0; j < m; ++j) {
                        if (rootsfound_[static_cast<std::size_t>(j)] != 0)
                            continue;
                        const double g0 = g_cur_[static_cast<std::size_t>(j)];
                        const double g1 = g_tmp_[static_cast<std::size_t>(j)];
                        if (std::isfinite(g0) && std::isfinite(g1) &&
                            ((g0 < 0.0 && g1 >= 0.0) || (g0 > 0.0 && g1 <= 0.0))) {
                            const int dir = g1 >= g0 ? +1 : -1;
                            if (!roots_->is_crossing_root(j, static_cast<double>(dir)))
                                continue;
                            int surf = -1, bnd = 0;
                            roots_->decode_cvode_slot(j, surf, bnd);
                            const int ev_idx = roots_->decode_event_idx(j);
                            if (surf >= 0 || ev_idx >= 0) {
                                bool dup = false;
                                for (const RootHit &ch : cvode_hits) {
                                    if (ch.surface == surf && ch.boundary == bnd &&
                                        ch.event_idx == ev_idx) {
                                        dup = true;
                                        break;
                                    }
                                }
                                if (!dup)
                                    cvode_hits.push_back(
                                        RootHit{surf, bnd, dir, false, false, ev_idx});
                            }
                        }
                    }
                }
                return deliver_root(t_cvode, std::move(cvode_hits), root_tol, y_ptr);
            }

            g_prev_ = g_cur_;
            t_scanned_ = t_screen_end;
            stepped_ = true;
            if (cvode_mid_step_) {
                impl_.restore_nominal_params(sens_);
                roots_->eval_all_cvode(impl_.model, t_b, y_internal_.data(), g_cur_.data());
                double t_rem_hit = std::numeric_limits<double>::infinity();
                std::vector<RootHit> rem_hits;
                screen_step(t_scanned_, t_b, root_tol, /*include_right_endpoint=*/true, t_rem_hit,
                            rem_hits);
                if (std::isfinite(t_rem_hit) && !rem_hits.empty()) {
                    return deliver_root(t_rem_hit, std::move(rem_hits), root_tol, nullptr);
                }
                g_prev_ = g_cur_;
                t_scanned_ = t_b;
                if (t_b >= target) {
                    if (t_b > target) {
                        if (CVodeGetDky(mem_, static_cast<sunrealtype>(target), 0, y_) !=
                            CV_SUCCESS) {
                            std::copy(y_internal_.begin(), y_internal_.end(), y_ptr);
                        }
                    } else {
                        std::copy(y_internal_.begin(), y_internal_.end(), y_ptr);
                    }
                    t_now_ = target;
                    read_at_ = std::numeric_limits<double>::quiet_NaN();
                    return AdvanceResult{};
                }
                if (reached_where_it_stands(target, cv_tout))
                    return AdvanceResult{};
                reinit_mid_step(t_b);
                if (std::isfinite(stop)) {
                    const int sflag = CVodeSetStopTime(mem_, stop);
                    if (sflag != CV_SUCCESS)
                        throw std::runtime_error(
                            "CVODES would not take the held run's stop time t = " +
                            std::to_string(stop) + ": flag " + std::to_string(sflag));
                }
                continue;
            }
            if (t_b >= target || flag == CV_TSTOP_RETURN) {
                if (t_b > target) {
                    if (CVodeGetDky(mem_, static_cast<sunrealtype>(target), 0, y_) != CV_SUCCESS) {
                        std::copy(y_internal_.begin(), y_internal_.end(), y_ptr);
                    }
                } else {
                    std::copy(y_internal_.begin(), y_internal_.end(), y_ptr);
                }
                t_now_ = target;
                read_at_ = std::numeric_limits<double>::quiet_NaN();
                return AdvanceResult{};
            }
        }
    }

    // To min(tout, stop), as run() integrates to an output with columns.
    void step_to(double tout, double stop) {
        const double target = std::min(tout, stop);
        int flag = std::isfinite(stop) ? CVodeSetStopTime(mem_, stop) : CVodeClearStopTime(mem_);
        if (flag != CV_SUCCESS)
            throw std::runtime_error("CVODES would not take the held run's stop time t = " +
                                     std::to_string(stop) + ": flag " + std::to_string(flag));
        // run() takes no rung while a switch time a column moves lies ahead:
        // its approach is left to CVODES, under the tolerances it started on
        // (see run(), on the issue #48 stop).
        const bool ladder = !(t_now_ < last_moving_instant_);
        while (true) {
            if (budget_.active())
                budget_.check();
            if (t_now_ >= target)
                break;
            while (rung_ < rungs_.size() && rungs_[rung_] <= t_now_ + 1e-15)
                ++rung_;
            sunrealtype tn = 0.0;
            double next_h = 0.0;
            CVodeGetCurrentTime(mem_, &tn);
            CVodeGetCurrentStep(mem_, &next_h);
            const bool one_step = ladder && rung_ < rungs_.size() &&
                                  static_cast<double>(tn) + std::abs(next_h) < target - 1e-15;
            const double t_before = t_now_;
            refuse_a_restart_too_far(mem_, impl_.model, y_, target, rtol_, atol_, atol_v_);
            sunrealtype t_ret = 0.0;
            flag = CVode(mem_, target, y_, &t_ret, one_step ? CV_ONE_STEP : CV_NORMAL);
            if (flag >= 0)
                refuse_a_clock_past_the_doubles(mem_); // issue #1838
            retry_while_advancing(mem_, target, y_, &t_ret, flag,
                                  "while integrating to the next output point", data_, [this] {
                                      if (budget_.active())
                                          budget_.check();
                                  });
            // Issue #1301, as run() refuses it.
            if (flag == CV_SUCCESS && t_ret == target && !inside_last_step(mem_, t_ret)) {
                sunrealtype tn_now = 0.0;
                sunrealtype hu = 0.0;
                CVodeGetCurrentTime(mem_, &tn_now);
                CVodeGetLastStep(mem_, &hu);
                std::ostringstream msg;
                msg << std::setprecision(17) << "CVODES returned the output time t=" << t_ret
                    << " from a step [" << (tn_now - hu) << ", " << tn_now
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
            if (flag < 0) {
                rethrow_pending_callback_error(data_);
                sunrealtype t_internal = t_now_;
                CVodeGetCurrentTime(mem_, &t_internal);
                throw SolverFailure(
                    cvode_failure_message(target, flag, data_, static_cast<double>(t_internal)),
                    cvode_failure_flag(flag, data_));
            }
            t_now_ = static_cast<double>(t_ret);
            stepped_ = true;
            if (one_step && flag == CV_SUCCESS) {
                // As run(): a step that bought nothing, or a max_steps batch
                // of single steps, ends the ladder.
                if (t_now_ <= t_before || ++single_steps_ >= impl_.max_steps) {
                    rung_ = rungs_.size();
                } else {
                    bool crossed = false;
                    while (rung_ < rungs_.size() && rungs_[rung_] <= t_now_ + 1e-15) {
                        ++rung_;
                        crossed = true;
                    }
                    sunrealtype t_tmp;
                    if (crossed && CVodeGetSens(mem_, &t_tmp, sens_.yS.arr) == CV_SUCCESS)
                        impl_.refresh_sens_error_floor(mem_, t_now_, y_, data_, sens_, n_);
                }
                // The step after a stop can outrun the one CVODES reported
                // next: it reports the step it cut to land on the stop. A
                // single step that passes the target leaves the state at its
                // end; the state at the target is read from the step, as
                // CV_NORMAL reads it (the columns are, in sensitivities()).
                if (t_now_ > target) {
                    if (CVodeGetDky(mem_, static_cast<sunrealtype>(target), 0, y_) != CV_SUCCESS)
                        throw std::runtime_error(
                            "CVODES could not read the state at t=" + std::to_string(target) +
                            " inside the step that passed it");
                    break;
                }
                continue;
            }
            if (t_now_ >= target - 1e-12)
                break;
        }
        t_now_ = target;
    }

    struct PendingRoot {
        bool active = false;
        double t = 0.0;
        std::vector<double> y;
        std::vector<double> s;
        AdvanceResult result;
    };

    Impl &impl_;
    void *mem_;
    SUNContext ctx_;
    N_Vector y_;
    CvodeUserData &data_;
    SensitivityState &sens_;
    std::vector<double> &codegen_param_buf_;
    WallClockBudget &budget_;
    std::vector<double> rungs_;
    std::size_t rung_ = 0;
    int single_steps_ = 0;
    double last_moving_instant_;
    double rtol_;
    double atol_;
    const std::vector<double> &atol_v_;
    int n_;
    int nc_;
    int max_steps_;
    HeldRootRuntime *roots_ = nullptr;
    const std::vector<double> *branches_ = nullptr;
    double t_end_;
    double t_restart_;
    double t_now_;
    double t_internal_;
    double t_scanned_;
    bool cvode_mid_step_ = false;
    bool stepped_ = false;
    std::vector<double> cols_;
    // The time cols_ was last read from CVODES at (sensitivities()).
    double read_at_ = std::numeric_limits<double>::quiet_NaN();
    std::vector<Crossing> crossings_;
    // The frames' own stop on the stretch the run is on (NaN: none), and the
    // instant a column enters ahead of there (null: the stop only leaves).
    double frame_stop_ = std::numeric_limits<double>::quiet_NaN();
    const HeldInstant *frame_ahead_ = nullptr;
    std::vector<double> f_scratch_;
    std::vector<double> y_internal_;
    std::vector<double> g_prev_;
    std::vector<double> g_cur_;
    std::vector<double> g_tmp_;
    std::vector<double> t_pts_buf_;
    std::vector<double> g_pts_buf_;
    std::vector<int> rootsfound_;
    NVectorGuard dky_tmp_;
    PendingRoot pending_root_;
    HeldRestartLimit restart_limit_;
};

} // namespace bngsim
