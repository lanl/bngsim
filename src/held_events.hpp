// The held engine's event runtime (issue #2056).

#pragma once

#include "held_engine.hpp"
#include "held_roots.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bngsim {

// Event runtime for the held engine (issue #2056): SBML L3 event semantics
// (priority, seeded RNG tie-breaking, UVFTT, delays, persistence, compartment
// size jumps, #947 strict-beside-non-strict twins, D6 chatter/Zeno guards, and
// EventCarry across continued legs). Lives on the stack of Impl::run_held (and
// Impl::run_held_columns in part 2).
class CvodeSimulator::Impl::HeldEventRuntime {
  public:
    HeldEventRuntime(Impl &impl, void *cvode_mem, SUNContext ctx, const HeldPlan &plan,
                     const SolverOptions &opts, double t_start, double t_end, double rtol,
                     double atol, const std::vector<double> &atol_v, bool sens_active = false)
        : impl_(impl), cvode_mem_(cvode_mem), ctx_(ctx), plan_(plan), t_start_(t_start),
          t_end_(t_end), rtol_(rtol), atol_(atol), atol_v_(atol_v), ns_(impl.model.n_species()),
          n_events_(impl.model.n_events()), sens_active_(sens_active), event_rng_(opts.event_seed),
          draw_binding_(impl.model, event_rng_),
          trigger_was_true(static_cast<std::size_t>(n_events_), false),
          trigger_changed_at(static_cast<std::size_t>(n_events_),
                             -std::numeric_limits<double>::infinity()),
          fell_in_batch_at(static_cast<std::size_t>(n_events_),
                           -std::numeric_limits<double>::infinity()),
          start_hold(static_cast<std::size_t>(n_events_), 0),
          flat_start(static_cast<std::size_t>(n_events_), 0),
          held_residual(static_cast<std::size_t>(n_events_), 0.0),
          event_dormant(static_cast<std::size_t>(n_events_), 0),
          event_last_fire_time(static_cast<std::size_t>(n_events_),
                               -std::numeric_limits<double>::infinity()),
          event_chatter_count(static_cast<std::size_t>(n_events_), 0),
          same_instant_fired(static_cast<std::size_t>(n_events_), 0),
          scheduled_touch_active(static_cast<std::size_t>(n_events_), 0),
          scheduled_touch_t(static_cast<std::size_t>(n_events_),
                            std::numeric_limits<double>::quiet_NaN()),
          event_to_root_idx_(static_cast<std::size_t>(n_events_), -1),
          event_moves_sched_(static_cast<std::size_t>(n_events_), false),
          event_is_scheduled_(static_cast<std::size_t>(n_events_), false) {
        start_hold_end_ = t_start_ + kStartHoldUlps * std::numeric_limits<double>::epsilon() *
                                         std::fabs(t_start_);
        for (std::size_t k = 0; k < plan_.event_roots.size(); ++k) {
            const int ei = plan_.event_roots[k].event_idx;
            if (ei >= 0 && ei < n_events_)
                event_to_root_idx_[static_cast<std::size_t>(ei)] = static_cast<int>(k);
        }
        for (std::size_t ei = 0;
             ei < plan_.event_meta.size() && ei < static_cast<std::size_t>(n_events_); ++ei) {
            event_moves_sched_[ei] = plan_.event_meta[ei].moves_schedule;
            event_is_scheduled_[ei] = plan_.event_meta[ei].is_scheduled;
        }
        // Build compartment size-jump follower graph (issues #1054, #1181).
        const auto &events = impl_.model.events();
        model_has_size_jumps_ = std::any_of(events.begin(), events.end(), [](const Event &e) {
            return !e.size_jump_compartment.empty();
        });
        if (model_has_size_jumps_) {
            std::vector<std::vector<int>> own_sp(static_cast<std::size_t>(n_events_));
            std::vector<std::vector<int>> fol_sp(static_cast<std::size_t>(n_events_));
            for (int ei = 0; ei < n_events_; ++ei) {
                const Event &e = events[static_cast<std::size_t>(ei)];
                if (e.size_jump_compartment.empty())
                    continue;
                for (std::size_t a = 0; a < e.assignments.size(); ++a) {
                    if (is_resize_rescale(e, a)) {
                        fol_sp[static_cast<std::size_t>(ei)].push_back(e.assignments[a].first);
                        jumps_have_followers_ = true;
                    } else {
                        own_sp[static_cast<std::size_t>(ei)].push_back(e.assignments[a].first);
                    }
                }
            }
            if (jumps_have_followers_) {
                jump_follows_.assign(static_cast<std::size_t>(n_events_), {});
                for (int a = 0; a < n_events_; ++a) {
                    if (fol_sp[static_cast<std::size_t>(a)].empty())
                        continue;
                    for (int b = 0; b < n_events_; ++b) {
                        if (a == b || own_sp[static_cast<std::size_t>(b)].empty())
                            continue;
                        bool hit = false;
                        for (int s : fol_sp[static_cast<std::size_t>(a)]) {
                            if (std::find(own_sp[static_cast<std::size_t>(b)].begin(),
                                          own_sp[static_cast<std::size_t>(b)].end(),
                                          s) != own_sp[static_cast<std::size_t>(b)].end()) {
                                hit = true;
                                break;
                            }
                        }
                        if (hit)
                            jump_follows_[static_cast<std::size_t>(a)].push_back(b);
                    }
                }
            }
        }
        read_trigger_support();
    }

    // The species each event's trigger reads.
    void read_trigger_support() {
        const auto &events = impl_.model.events();
        // Precompute species support of each event trigger (used to detect
        // whether a scheduled pure-clock event's inputs were mutated in-batch).
        trigger_species_support_.resize(static_cast<std::size_t>(n_events_));
        rate_at_crossing_.resize(static_cast<std::size_t>(n_events_));
        reads_a_moving_species_.assign(static_cast<std::size_t>(n_events_), 0);
        // A species no reaction changes has no rate (a counter that only
        // events set): a trigger that reads no other has no clock to carry
        // (short_of_taken_crossing), and no rate to record at its crossing.
        std::vector<char> moves(static_cast<std::size_t>(ns_), 0);
        for (const StoichEntry &e : impl_.model.stoichiometry()) {
            if (e.species_index >= 1 && e.species_index <= ns_)
                moves[static_cast<std::size_t>(e.species_index - 1)] = 1;
        }
        for (int ei = 0; ei < n_events_; ++ei) {
            const auto ui = static_cast<std::size_t>(ei);
            impl_.model.expression_support(events[ui].trigger_expr_idx,
                                           &trigger_species_support_[ui], nullptr);
            for (int sp : trigger_species_support_[ui])
                if (sp >= 0 && sp < ns_ && moves[static_cast<std::size_t>(sp)] != 0)
                    reads_a_moving_species_[ui] = 1;
        }
        // The support leaves out a clock the trigger reads through a flag (`w > 0.5`, with w
        // the switch `X > a`), as the run holds the flag's switch. The plan names it.
        trigger_reads_ = trigger_species_support_;
        for (std::size_t ei = 0; ei < std::min(trigger_reads_.size(), plan_.event_meta.size());
             ++ei) {
            const auto &clocks = plan_.event_meta[ei].clocks;
            trigger_reads_[ei].insert(trigger_reads_[ei].end(), clocks.begin(), clocks.end());
        }
    }

    void attach_roots(HeldRootRuntime *rt) {
        roots_ = rt;
        if (roots_ != nullptr) {
            roots_->event_dormant = &event_dormant;
            roots_->event_start_hold = &start_hold;
            roots_->trigger_was_true = &trigger_was_true;
            roots_->start_hold_end = start_hold_end_;
        }
    }

    void attach_branches(const std::vector<double> *b) { branches_ = b; }

    int n_events() const { return n_events_; }

    bool moves_schedule(int ei) const {
        return ei >= 0 && ei < n_events_ && event_moves_sched_[static_cast<std::size_t>(ei)];
    }

    // Whether event `fired` moves a scheduled crossing of event `ei`'s trigger: a clock it reads,
    // the rate that clock counts at, or the threshold.
    bool moves_trigger(int fired, int ei) const {
        if (!moves_schedule(fired))
            return false;
        const auto &moved = plan_.event_meta[static_cast<std::size_t>(fired)].moved_triggers;
        return std::binary_search(moved.begin(), moved.end(), ei);
    }

    double earliest_pending() const {
        if (pending_changed_) {
            double best = std::numeric_limits<double>::infinity();
            for (const PendingEvent &pe : pending_events_) {
                if (pe.apply_time < best)
                    best = pe.apply_time;
            }
            cached_earliest_pending_ = best;
            pending_changed_ = false;
        }
        return cached_earliest_pending_;
    }

    void sync_event_roots() {
        if (roots_ != nullptr)
            roots_->sync_directions();
    }

    bool init_at_start(double t0, const double *x, std::vector<int> &t0_firing) {
        t0_firing.clear();
        auto &model = impl_.model;
        const auto &events = model.events();
        auto &eval = model.evaluator();

        const NetworkModel::EventCarry *carry = model.event_carry_for(t0, n_events_);
        const auto &carried = impl_.held_clocks_carried;
        if (carry != nullptr && carry->t == carried.t) {
            steps_before_ = carried.steps;
            if (carried.rate_at_crossing.size() == rate_at_crossing_.size())
                rate_at_crossing_ = carried.rate_at_crossing;
        }
        if (carry != nullptr) {
            for (const auto &ce : carry->pending) {
                if (ce.event_idx < 0 || ce.event_idx >= n_events_)
                    continue;
                pending_changed_ = true;
                pending_events_.push_back(
                    PendingEvent{ce.event_idx, ce.apply_time, ce.frozen_values});
            }
        }
        impl_.sync_model_at(t0, x, ns_);
        // Each trigger where the leg starts. One the schedule places keeps the
        // value the last leg left it with where its clocks stand a rounding
        // short of the crossing that leg took (issue #2383).
        std::vector<char> now(static_cast<std::size_t>(n_events_), 0);
        for (int i = 0; i < n_events_; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            const bool held = carry != nullptr && carry->trigger[ui] != 0;
            if (carry == nullptr)
                now[ui] = eval.evaluate(events[ui].trigger_expr_idx) > 0.5;
            else if (!event_is_scheduled_[ui])
                now[ui] = kept(i, eval.evaluate(events[ui].trigger_expr_idx) > 0.5, held);
            else
                now[ui] = turns_at_once(i, t0) ? held : read_scheduled_trigger(i, t0, x, held);
        }
        if (carry != nullptr && !pending_events_.empty()) {
            pending_changed_ = true;
            pending_events_.erase(std::remove_if(pending_events_.begin(), pending_events_.end(),
                                                 [&](const PendingEvent &pe) {
                                                     const auto ui =
                                                         static_cast<std::size_t>(pe.event_idx);
                                                     return !events[ui].persistent && now[ui] == 0;
                                                 }),
                                  pending_events_.end());
        }

        for (int i = 0; i < n_events_; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            trigger_was_true[ui] =
                (carry != nullptr) ? (carry->trigger[ui] != 0) : events[ui].initial_value;
            const bool now_true = now[ui] != 0;
            if (now_true && !trigger_was_true[ui])
                t0_firing.push_back(i);
            // A leg that takes over a trigger true where the last one left it
            // and reads it false: a clock the last leg fired on, a rounding
            // error short of its threshold (at (c >= 5) on a leg ending at 5).
            if (carry != nullptr && trigger_was_true[ui] && !now_true)
                fell_in_batch_at[ui] = t0;
            trigger_was_true[ui] = now_true;
        }
        return !t0_firing.empty() || t0 >= earliest_pending();
    }

    void finish_at_start(double t0, const double *x, bool t0_fired) {
        auto &model = impl_.model;
        const auto &events = model.events();
        auto &eval = model.evaluator();
        if (t0_fired) {
            impl_.sync_model_at(t0, x, ns_);
            for (int ei = 0; ei < n_events_; ++ei) {
                const auto ui = static_cast<std::size_t>(ei);
                const bool was = trigger_was_true[ui];
                trigger_was_true[ui] =
                    event_is_scheduled_[ui]
                        ? read_scheduled_trigger(ei, t0, x, was)
                        : kept(ei, eval.evaluate(events[ui].trigger_expr_idx) > 0.5, was);
            }
            if (!pending_events_.empty()) {
                pending_changed_ = true;
                pending_events_.erase(
                    std::remove_if(pending_events_.begin(), pending_events_.end(),
                                   [&](const PendingEvent &pe) {
                                       const auto ui = static_cast<std::size_t>(pe.event_idx);
                                       return !events[ui].persistent && !trigger_was_true[ui];
                                   }),
                    pending_events_.end());
            }
        }
        // Issues #340, #934: triggers that start exactly on their threshold.
        {
            std::vector<double> t0_x;
            double delta = 1e-6;
            auto state_at = [&](double step) {
                std::vector<double> f(static_cast<std::size_t>(ns_), 0.0);
                impl_.sync_model_at(t0, t0_x.data(), ns_);
                model.compute_derivs(t0 + step, t0_x.data(), f.data());
                std::vector<double> xs(t0_x);
                for (int j = 0; j < ns_; ++j)
                    xs[static_cast<std::size_t>(j)] += step * f[static_cast<std::size_t>(j)];
                return xs;
            };
            for (int ei = 0; ei < n_events_; ++ei) {
                const auto ui = static_cast<std::size_t>(ei);
                if (trigger_was_true[ui])
                    continue;
                const int gidx = model.event_trigger_residual_expr(ei);
                if (gidx < 0 || eval.evaluate(gidx) != 0.0)
                    continue;
                if (t0_x.empty()) {
                    t0_x.assign(x, x + ns_);
                    std::vector<double> f0(static_cast<std::size_t>(ns_), 0.0);
                    model.compute_derivs(
                        std::nextafter(t0, std::numeric_limits<double>::infinity()), x, f0.data());
                    for (int j = 0; j < ns_; ++j) {
                        const auto uj = static_cast<std::size_t>(j);
                        if (t0_x[uj] != 0.0 && f0[uj] != 0.0)
                            delta = std::min(delta, 1e-6 * std::fabs(t0_x[uj] / f0[uj]));
                    }
                }
                const std::vector<double> x_full = state_at(delta);
                const std::vector<double> x_half = state_at(0.5 * delta);
                impl_.sync_model_at(t0 + delta, x_full.data(), ns_);
                const double g_full = eval.evaluate(gidx);
                const bool leaves_into_true = eval.evaluate(events[ui].trigger_expr_idx) > 0.5;
                impl_.sync_model_at(t0 + 0.5 * delta, x_half.data(), ns_);
                const double g_half = eval.evaluate(gidx);
                impl_.sync_model_at(t0, t0_x.data(), ns_);
                const bool first_order =
                    g_full != 0.0 && g_half != 0.0 && std::fabs(g_full / g_half) < 3.0;
                start_hold[ui] = (first_order && leaves_into_true) ? 0 : 1;
                flat_start[ui] = first_order ? 0 : 1;
            }
        }
        sync_event_roots();
    }

    void on_advance(double /*t_prev*/, double t_now, const double *x, bool at_output) {
        auto &model = impl_.model;
        const auto &events = model.events();

        // Re-arm scheduled touch triggers once t_now moves past their plateau. One is true only
        // there (`time == 2 || time == 3`), and falls even where `t_now` is on the next touch.
        bool lapsed = false;
        for (int ei = 0; ei < n_events_; ++ei) {
            const auto ui = static_cast<std::size_t>(ei);
            if (scheduled_touch_active[ui] == 0 || one_switch_instant(t_now, scheduled_touch_t[ui]))
                continue;
            scheduled_touch_active[ui] = 0;
            if (trigger_was_true[ui]) {
                trigger_was_true[ui] = false;
                trigger_changed_at[ui] = t_now;
                if (!events[ui].persistent)
                    lapsed = true;
            }
        }
        if (lapsed && !pending_events_.empty()) {
            pending_changed_ = true;
            pending_events_.erase(
                std::remove_if(pending_events_.begin(), pending_events_.end(),
                               [&](const PendingEvent &pe) {
                                   const auto ui = static_cast<std::size_t>(pe.event_idx);
                                   return !trigger_was_true[ui] && !events[ui].persistent;
                               }),
                pending_events_.end());
        }

        // GH #95: re-arm dormant clamp events at output rows when assigned
        // species climb back above the atol noise floor.
        if (at_output) {
            const double rearm_floor = REARM_TOL_FACTOR * atol_;
            bool rearmed = false;
            for (int ei = 0; ei < n_events_; ++ei) {
                const auto ui = static_cast<std::size_t>(ei);
                if (event_dormant[ui] == 0)
                    continue;
                double mag = 0.0;
                for (const auto &asg : events[ui].assignments)
                    mag = std::max(mag, std::fabs(x[asg.first]));
                if (mag > rearm_floor) {
                    event_dormant[ui] = 0;
                    event_chatter_count[ui] = 0;
                    rearmed = true;
                }
            }
            if (rearmed)
                sync_event_roots();
        }
    }

    // Host::read_triggers.
    std::vector<char> read_triggers(double t, const double *x) {
        impl_.sync_model_at(t, x, ns_);
        impl_.model.evaluate_deferred_functions();
        std::vector<char> holds;
        for (int ei = 0; ei < n_events_; ++ei)
            holds.push_back(!event_is_scheduled_[static_cast<std::size_t>(ei)] &&
                            read_trigger_raw(ei, t));
        return holds;
    }

    // Host::triggers_held.
    std::vector<char> triggers_held() const {
        return {trigger_was_true.begin(), trigger_was_true.end()};
    }

    // Host::hold_triggers.
    void hold_triggers(std::vector<signed char> sides) { held_side_ = std::move(sides); }

    bool fire_events(double t_now, double *x, const std::vector<HeldEventStop> &scheduled_stops,
                     const std::vector<RootHit> &root_hits, const std::vector<int> &seed_risers,
                     double root_tol, bool on_crossing,
                     const std::function<void(int)> &on_after_fire, std::vector<int> &fired_events,
                     std::vector<held::HeldEventFireInfo> *fire_records = nullptr) {
        if (fire_records != nullptr)
            fire_records->clear();
        const bool reads_again = just_after_last_read(t_now);
        auto &model = impl_.model;
        const auto &events = model.events();
        auto &eval = model.evaluator();

        auto refuse_flat_start_fire = [&](int ei) {
            if (!sens_active_ || flat_start[static_cast<std::size_t>(ei)] == 0)
                return;
            sunrealtype h0 = 0.0;
            if (cvode_mem_ != nullptr)
                CVodeGetActualInitStep(cvode_mem_, &h0);
            const double at_start_until =
                start_hold_end_ +
                100.0 * std::numeric_limits<double>::epsilon() *
                    (std::fabs(start_hold_end_) + std::fabs(static_cast<double>(h0)));
            if (!(t_now > at_start_until)) {
                throw SensitivityUnsupported(
                    "Forward sensitivity (held engine): event '" +
                    events[static_cast<std::size_t>(ei)].id + "' fires at t=" + diag_number(t_now) +
                    " where its trigger starts on its threshold and leaves with no "
                    "first-order motion. The time it fires has no derivative there: "
                    "what moves the threshold, or the trajectory's first motion, moves it from the "
                    "start to later. Drop sensitivities for this run.");
            }
        };

        std::vector<double> chatter_y_before(x, x + ns_);
        impl_.sync_model_at(t_now, x, ns_);
        model.evaluate_deferred_functions();

        // Map scheduled stops and root hits at this instant by event index.
        const std::vector<const HeldEventStop *> sched_by_ev = stops_by_event(scheduled_stops);
        std::vector<int> root_dir_by_ev(static_cast<std::size_t>(n_events_), 0);
        for (const RootHit &h : root_hits) {
            if (h.event_idx >= 0 && h.event_idx < n_events_)
                root_dir_by_ev[static_cast<std::size_t>(h.event_idx)] = h.direction;
        }

        // For rooted continuous-residual events that landed right on g == 0
        // (e.g. strict `>` or `>=` crossing), determine post-crossing truth via
        // directional derivative along f(t_now, x), into crossing_override_. Read again a double
        // later, a trigger keeps the side it took there.
        std::vector<double> f_probe;
        auto ensure_f_probe = [&]() {
            if (f_probe.empty()) {
                f_probe.assign(static_cast<std::size_t>(ns_), 0.0);
                model.compute_derivs(t_now, x, f_probe.data());
                impl_.sync_model_at(t_now, x, ns_);
            }
        };
        auto eval_er_residual = [&](int ei) -> double {
            const int eri = event_to_root_idx_[static_cast<std::size_t>(ei)];
            if (eri >= 0 && roots_ != nullptr &&
                static_cast<std::size_t>(eri) < roots_->event_roots.size()) {
                const auto &er = roots_->event_roots[static_cast<std::size_t>(eri)];
                if (er.has_residual && er.residual_id >= 0)
                    return eval.evaluate(er.residual_id);
            }
            const int gidx = model.event_trigger_residual_expr(ei);
            return gidx >= 0 ? eval.evaluate(gidx) : 0.0;
        };
        auto eval_er_gdot = [&](int ei) -> double {
            const int eri = event_to_root_idx_[static_cast<std::size_t>(ei)];
            if (eri < 0 || roots_ == nullptr ||
                static_cast<std::size_t>(eri) >= roots_->event_roots.size())
                return 0.0;
            const auto &er = roots_->event_roots[static_cast<std::size_t>(eri)];
            const auto &hr = plan_.event_roots[static_cast<std::size_t>(eri)];
            if (!er.has_residual)
                return 0.0;
            ensure_f_probe();
            double gdot = er.gt_id >= 0 ? eval.evaluate(er.gt_id) : 0.0;
            for (std::size_t k = 0; k < hr.gx.size(); ++k) {
                const int sp = hr.gx[k].species;
                if (sp >= 0 && sp < ns_)
                    gdot += eval.evaluate(er.gx_ids[k]) * f_probe[static_cast<std::size_t>(sp)];
            }
            if (gdot == 0.0 && er.residual_id >= 0) {
                const double dt = std::max(root_tol > 0.0 ? root_tol : 0.0,
                                           1e-12 * std::max(1.0, std::fabs(t_now)));
                std::vector<double> xp(x, x + ns_);
                for (int si = 0; si < ns_; ++si)
                    xp[static_cast<std::size_t>(si)] += dt * f_probe[static_cast<std::size_t>(si)];
                impl_.sync_model_at(t_now + dt, xp.data(), ns_);
                const double gp = eval.evaluate(er.residual_id);
                impl_.sync_model_at(t_now, x, ns_);
                gdot = gp;
            }
            return gdot;
        };

        keep_sides_taken(reads_again, t_now, x, eval_er_residual);
        for (int ei = 0; ei < n_events_; ++ei) {
            const auto ui = static_cast<std::size_t>(ei);
            if (root_dir_by_ev[ui] == 0)
                continue;
            const int eri = event_to_root_idx_[ui];
            if (eri < 0 || roots_ == nullptr ||
                static_cast<std::size_t>(eri) >= roots_->event_roots.size())
                continue;
            const auto &er = roots_->event_roots[static_cast<std::size_t>(eri)];
            if (!er.has_residual || er.is_equality)
                continue;
            const bool now_raw = read_trigger_raw(ei, t_now);
            if (root_dir_by_ev[ui] > 0 && !trigger_was_true[ui] && !now_raw) {
                if (eval_er_gdot(ei) > 0.0) {
                    crossing_override_[ui] = +1;
                    crossing_g0_[ui] = eval_er_residual(ei);
                }
            } else if (root_dir_by_ev[ui] < 0 && trigger_was_true[ui] && now_raw) {
                if (eval_er_gdot(ei) < 0.0) {
                    crossing_override_[ui] = -1;
                    crossing_g0_[ui] = eval_er_residual(ei);
                }
            }
        }

        // Determine initial risers for this batch.
        std::vector<int> firing_in;
        if (!seed_risers.empty()) {
            firing_in = seed_risers;
        } else {
            bool lapsed = false;
            for (int ei = 0; ei < n_events_; ++ei) {
                const auto ui = static_cast<std::size_t>(ei);
                if (t_now < trigger_changed_at[ui])
                    continue;
                const HeldEventStop *st = sched_by_ev[ui];
                bool now_true = false;
                if (event_is_scheduled_[ui] && (st == nullptr || st->to_come)) {
                    // The schedule has each of its crossings, and one a rounding error off may be
                    // here.
                    now_true =
                        trigger_was_true[ui] || (st != nullptr && read_trigger_raw(ei, t_now));
                } else if (st != nullptr && !st->reads_state) {
                    if (st->touch) {
                        if (scheduled_touch_active[ui] != 0 &&
                            one_switch_instant(t_now, scheduled_touch_t[ui])) {
                            now_true = trigger_was_true[ui];
                        } else {
                            now_true = st->fires_after || read_trigger_raw(ei, t_now);
                        }
                    } else {
                        now_true = st->fires_after;
                        // The clocks' rates where the schedule takes this
                        // crossing, for a clock an event stops before the
                        // trigger is read again (short_of_taken_crossing).
                        const auto &support = trigger_species_support_[ui];
                        if (reads_a_moving_species_[ui] != 0) {
                            ensure_f_probe();
                            auto &rates = rate_at_crossing_[ui];
                            rates.resize(support.size());
                            for (std::size_t k = 0; k < support.size(); ++k)
                                rates[k] = support[k] >= 0 && support[k] < ns_
                                               ? f_probe[static_cast<std::size_t>(support[k])]
                                               : 0.0;
                        }
                        // A trigger that fell on what a batch wrote and rises
                        // again within one instant of it fell by its clock's
                        // rounding alone: an event that set its clock to its
                        // value at the trigger (`at 2 after (S >= 1.5),
                        // fromTrigger=true: S = S`, SBML 01798) set it to the
                        // threshold, where the trigger holds, a rounding error
                        // short of it. It holds still and does not fire again.
                        if (now_true && !trigger_was_true[ui] &&
                            std::isfinite(fell_in_batch_at[ui]) &&
                            one_switch_instant(t_now, fell_in_batch_at[ui]))
                            trigger_was_true[ui] = true;
                    }
                } else if (st != nullptr && st->reads_state && st->strict && !st->touch) {
                    now_true = kept(ei, read_trigger_at_t_plus(ei, t_now, x), trigger_was_true[ui]);
                } else if (crossing_override_[ui] != 0) {
                    now_true = (crossing_override_[ui] > 0);
                } else {
                    const int eri = event_to_root_idx_[ui];
                    const bool is_eq =
                        eri >= 0 && roots_ != nullptr &&
                        static_cast<std::size_t>(eri) < roots_->event_roots.size() &&
                        roots_->event_roots[static_cast<std::size_t>(eri)].is_equality;
                    if (is_eq && root_dir_by_ev[ui] != 0 && !trigger_was_true[ui]) {
                        now_true = true;
                    } else {
                        now_true = kept(ei, read_trigger_raw(ei, t_now), trigger_was_true[ui]);
                    }
                }

                // Track plateau touch activations (e.g. event_touch_tie #1618).
                if (now_true && !trigger_was_true[ui] && st != nullptr && st->touch) {
                    scheduled_touch_active[ui] = 1;
                    scheduled_touch_t[ui] = t_now;
                }

                if (now_true && !trigger_was_true[ui] && event_dormant[ui] == 0) {
                    refuse_flat_start_fire(ei);
                    firing_in.push_back(ei);
                }
                if (!now_true && !events[ui].persistent)
                    lapsed = true;
                if (trigger_was_true[ui] != now_true)
                    trigger_changed_at[ui] = t_now;
                trigger_was_true[ui] = now_true;
            }
            if (lapsed && !pending_events_.empty()) {
                pending_changed_ = true;
                pending_events_.erase(
                    std::remove_if(pending_events_.begin(), pending_events_.end(),
                                   [&](const PendingEvent &pe) {
                                       const auto ui = static_cast<std::size_t>(pe.event_idx);
                                       return !trigger_was_true[ui] && !events[ui].persistent;
                                   }),
                    pending_events_.end());
            }
        }

        const bool any_due = t_now >= earliest_pending();
        if (firing_in.empty() && !any_due)
            return false;

        // ── Same-instant SBML L3 drain (faithful to process_firing_batch) ───
        struct ExecInstance {
            int event_idx = -1;
            std::vector<double> snapshot_vals;
            std::vector<double> jump_bases;
            std::vector<double> x_at_trigger;
            std::vector<double> b_at_trigger;
            std::optional<std::size_t> armed_by;
            std::optional<std::size_t> read_after;
            double delay = 0.0;
            bool done = false;
            bool from_delay = false;
            bool awaits_jumps = false;
            bool stood_down = false;
            bool is_cascade = false;
        };

        auto make_instance = [&](int ei, std::optional<std::size_t> armed_by = std::nullopt,
                                 bool is_cascade = false) -> ExecInstance {
            ExecInstance inst;
            inst.event_idx = ei;
            inst.armed_by = armed_by;
            inst.is_cascade = is_cascade;
            const auto &ev = events[static_cast<std::size_t>(ei)];
            if (fire_records != nullptr) {
                inst.x_at_trigger.assign(x, x + ns_);
                if (!fire_records->empty())
                    inst.read_after = fire_records->size() - 1;
                if (branches_ != nullptr)
                    inst.b_at_trigger = *branches_;
            }
            if (ev.use_values_from_trigger_time) {
                inst.snapshot_vals.reserve(ev.assignments.size());
                for (const auto &[sp_idx0, val_expr_idx] : ev.assignments) {
                    (void)sp_idx0;
                    inst.snapshot_vals.push_back(eval.evaluate(val_expr_idx));
                }
            }
            double d = ev.delay;
            if (ev.delay_expr_idx >= 0)
                d = eval.evaluate(ev.delay_expr_idx);
            const double tol = 1e-9 * std::max(1.0, std::fabs(t_now));
            if (!std::isfinite(d) || d < -tol) {
                const std::string id = ev.id.empty() ? std::to_string(ei) : ev.id;
                throw std::runtime_error("event '" + id + "' fired at t=" + diag_number(t_now) +
                                         " with delay " + diag_number(d) +
                                         "; an event delay must be a finite, non-negative number");
            }
            inst.delay = d < 0.0 ? 0.0 : d;
            if (jumps_have_followers_ && !ev.size_jump_compartment.empty() &&
                ev.use_values_from_trigger_time) {
                inst.jump_bases.reserve(ev.assignments.size());
                for (const auto &asg : ev.assignments)
                    inst.jump_bases.push_back(x[asg.first]);
            }
            return inst;
        };

        std::vector<bool> prev = trigger_was_true;

        // Issue #947: hold strict comparison beside its non-strict twin on the
        // same continuous residual to a second sub-instant.
        std::vector<std::pair<int, int>> held_strict;
        if (on_crossing && firing_in.size() > 1) {
            std::vector<int> pairable;
            for (int ei : firing_in)
                if (events[static_cast<std::size_t>(ei)].size_jump_compartment.empty())
                    pairable.push_back(ei);
            held_strict = model.strict_beside_non_strict(pairable);
        }
        if (!held_strict.empty()) {
            const std::vector<double> x_now(x, x + ns_);
            std::vector<double> f_back;
            sunrealtype h_last = 0.0;
            sunrealtype t_cur = 0.0;
            if (cvode_mem_ != nullptr) {
                CVodeGetLastStep(cvode_mem_, &h_last);
                CVodeGetCurrentTime(cvode_mem_, &t_cur);
            }
            const double step_from =
                static_cast<double>(t_cur) - std::fabs(static_cast<double>(h_last));
            NVectorGuard x_dky(ctx_ != nullptr ? N_VNew_Serial(static_cast<sunindextype>(ns_), ctx_)
                                               : nullptr);
            const double eps = std::numeric_limits<double>::epsilon();
            const double delta0 =
                2.0 *
                std::max(100.0 * eps * (std::fabs(t_now) + std::fabs(static_cast<double>(h_last))),
                         kSwitchInstantUlps * eps * std::max(std::fabs(t_now), 1.0));
            std::vector<double> x_back(static_cast<std::size_t>(ns_), 0.0);
            auto back = [&](double d) {
                const double tb = t_now - d;
                if (cvode_mem_ != nullptr && static_cast<N_Vector>(x_dky) != nullptr &&
                    h_last != 0.0 && tb >= step_from && tb <= static_cast<double>(t_cur) &&
                    CVodeGetDky(cvode_mem_, tb, 0, x_dky) == CV_SUCCESS) {
                    impl_.sync_model_at(tb, x_dky.data(), ns_);
                    return;
                }
                if (f_back.empty()) {
                    f_back.assign(static_cast<std::size_t>(ns_), 0.0);
                    model.compute_derivs(t_now, x_now.data(), f_back.data());
                }
                for (int si = 0; si < ns_; ++si)
                    x_back[static_cast<std::size_t>(si)] = x_now[static_cast<std::size_t>(si)] -
                                                           d * f_back[static_cast<std::size_t>(si)];
                impl_.sync_model_at(tb, x_back.data(), ns_);
            };
            std::vector<std::pair<int, int>> crossing;
            for (const auto &[ei, twin] : held_strict) {
                const double g0 = residual_now(ei);
                bool on_it = false;
                double d = delta0;
                for (int k = 0; k <= kHeldProbeDoublings && !on_it; ++k, d *= 2.0) {
                    back(d);
                    const bool twin_before =
                        eval.evaluate(events[static_cast<std::size_t>(twin)].trigger_expr_idx) >
                        0.5;
                    const double g1 = residual_now(ei);
                    back(2.0 * d);
                    const double g2 = residual_now(ei);
                    const double d1 = g0 - g1;
                    const double d2 = g1 - g2;
                    on_it = !twin_before && d1 * d2 > 0.0 &&
                            std::fabs(d1 - d2) <= 0.5 * std::max(std::fabs(d1), std::fabs(d2));
                }
                impl_.sync_model_at(t_now, x_now.data(), ns_);
                if (on_it)
                    crossing.emplace_back(ei, twin);
            }
            held_strict = std::move(crossing);
        }

        std::vector<char> held;
        std::vector<double> held_at;
        if (!held_strict.empty()) {
            held.assign(static_cast<std::size_t>(n_events_), 0);
            held_at.assign(static_cast<std::size_t>(n_events_), 0.0);
            for (const auto &pair : held_strict) {
                held[static_cast<std::size_t>(pair.first)] = 1;
                held_at[static_cast<std::size_t>(pair.first)] = residual_now(pair.first);
            }
        }

        std::vector<ExecInstance> queue;
        queue.reserve(firing_in.size());
        const bool jumps_seeded =
            model_has_size_jumps_ && std::any_of(firing_in.begin(), firing_in.end(), [&](int ei) {
                return !events[static_cast<std::size_t>(ei)].size_jump_compartment.empty();
            });
        for (int ei : firing_in) {
            if (!held.empty() && held[static_cast<std::size_t>(ei)] != 0)
                continue;
            if (jumps_seeded &&
                events[static_cast<std::size_t>(ei)].size_jump_compartment.empty()) {
                ExecInstance inst;
                inst.event_idx = ei;
                inst.delay = 0.0;
                inst.awaits_jumps = true;
                queue.push_back(std::move(inst));
            } else {
                queue.push_back(make_instance(ei));
            }
        }
        if (jumps_seeded) {
            // Issue #1181: rescale once per compartment when multiple size jumps coincide.
            std::vector<std::pair<std::string, std::vector<std::size_t>>> by_comp;
            for (std::size_t k = 0; k < queue.size(); ++k) {
                const Event &ev = events[static_cast<std::size_t>(queue[k].event_idx)];
                if (queue[k].done || queue[k].from_delay || ev.size_jump_compartment.empty())
                    continue;
                auto at = std::find_if(by_comp.begin(), by_comp.end(), [&](const auto &one) {
                    return one.first == ev.size_jump_compartment;
                });
                if (at == by_comp.end())
                    by_comp.push_back({ev.size_jump_compartment, {k}});
                else
                    at->second.push_back(k);
            }
            for (const auto &[comp, ks] : by_comp) {
                if (ks.size() < 2)
                    continue;
                ExecInstance &first = queue[ks.front()];
                const Event &ev0 = events[static_cast<std::size_t>(first.event_idx)];
                if (ev0.size_jump_before_expr < 0 ||
                    first.snapshot_vals.size() != ev0.assignments.size())
                    continue;
                std::vector<int> jumps_of_comp;
                std::vector<char> in_batch(static_cast<std::size_t>(n_events_), 0);
                for (int ei = 0; ei < n_events_; ++ei)
                    if (events[static_cast<std::size_t>(ei)].size_jump_compartment == comp)
                        jumps_of_comp.push_back(ei);
                for (std::size_t k : ks)
                    in_batch[static_cast<std::size_t>(queue[k].event_idx)] = 1;
                const std::vector<double> x_now(x, x + ns_);
                impl_.sync_model_at(t_now, x_now.data(), ns_);
                const double before_now = eval.evaluate(ev0.size_jump_before_expr);
                std::vector<char> trig_now(jumps_of_comp.size(), 0);
                for (std::size_t j = 0; j < jumps_of_comp.size(); ++j)
                    trig_now[j] = read_trigger_raw(jumps_of_comp[j], t_now) ? 1 : 0;
                std::vector<double> f(static_cast<std::size_t>(ns_), 0.0);
                model.compute_derivs(t_now, x_now.data(), f.data());
                sunrealtype h_last = 0.0;
                if (cvode_mem_ != nullptr)
                    CVodeGetLastStep(cvode_mem_, &h_last);
                const double eps = std::numeric_limits<double>::epsilon();
                double delta =
                    2.0 * std::max(100.0 * eps *
                                       (std::fabs(t_now) + std::fabs(static_cast<double>(h_last))),
                                   kSwitchInstantUlps * eps * std::max(std::fabs(t_now), 1.0));
                double before_pre = std::numeric_limits<double>::quiet_NaN();
                std::vector<double> x_pre(static_cast<std::size_t>(ns_), 0.0);
                for (int attempt = 0; attempt < 40 && std::isnan(before_pre);
                     ++attempt, delta *= 2.0) {
                    const double t_pre = t_now - delta;
                    for (int si = 0; si < ns_; ++si)
                        x_pre[static_cast<std::size_t>(si)] =
                            x_now[static_cast<std::size_t>(si)] -
                            delta * f[static_cast<std::size_t>(si)];
                    impl_.sync_model_at(t_pre, x_pre.data(), ns_);
                    std::size_t changed = 0;
                    bool batch_pre = true;
                    for (std::size_t j = 0; j < jumps_of_comp.size(); ++j) {
                        const bool pre = read_trigger_raw(jumps_of_comp[j], t_pre);
                        changed += (pre != (trig_now[j] != 0)) ? 1 : 0;
                        if (in_batch[static_cast<std::size_t>(jumps_of_comp[j])] != 0 && pre)
                            batch_pre = false;
                    }
                    if (batch_pre && changed == 2 * ks.size())
                        before_pre = eval.evaluate(ev0.size_jump_before_expr);
                    else if (changed > 2 * ks.size())
                        break;
                }
                impl_.sync_model_at(t_now, x_now.data(), ns_);
                if (!std::isfinite(before_now) || before_now == 0.0) {
                    throw std::runtime_error(
                        "the size of compartment '" + comp + "' jumps " +
                        std::to_string(ks.size()) + " times at t=" + diag_number(t_now) +
                        ", and its size before the first of those jumps reads " +
                        diag_number(before_now) +
                        " there, which bngsim cannot rescale its concentrations by once for the "
                        "whole instant. Give the jumps times apart.");
                }
                if (std::isnan(before_pre)) {
                    throw std::runtime_error(
                        "the size of compartment '" + comp + "' jumps " +
                        std::to_string(ks.size()) + " times at t=" + diag_number(t_now) +
                        ", and bngsim could not read it just before that instant, where each of "
                        "those jumps has yet to happen and no other has, to rescale its "
                        "concentrations once by the whole instant. Give the jumps times apart.");
                }
                double scale = before_pre / before_now;
                if (!(std::fabs(before_pre - before_now) >
                      1e-9 * std::max(std::fabs(before_pre), std::fabs(before_now))))
                    scale = 1.0;
                if (scale != 1.0 && sens_active_) {
                    throw SensitivityUnsupported(
                        "Forward sensitivity (held engine): at t=" + diag_number(t_now) +
                        " the size of compartment '" + comp + "' jumps " +
                        std::to_string(ks.size()) +
                        " times in one held batch, and its concentrations are rescaled once by the "
                        "whole instant. The derivative of that rescale is not implemented. "
                        "The trajectory itself is unaffected; run without sensitivities, or give "
                        "the jumps times apart.");
                }
                for (std::size_t a = 0; a < ev0.assignments.size(); ++a)
                    if (!is_resize_rescale(ev0, a))
                        first.snapshot_vals[a] *= scale;
                for (std::size_t m = 1; m < ks.size(); ++m)
                    queue[ks[m]].stood_down = true;
            }
        }
        if (any_due) {
            pending_changed_ = true;
            auto keep = pending_events_.begin();
            for (auto it = pending_events_.begin(); it != pending_events_.end(); ++it) {
                if (!(t_now >= it->apply_time)) {
                    if (keep != it)
                        *keep = std::move(*it);
                    ++keep;
                    continue;
                }
                ExecInstance inst;
                inst.event_idx = it->event_idx;
                inst.snapshot_vals = std::move(it->frozen_values);
                inst.delay = 0.0;
                inst.from_delay = true;
                queue.push_back(std::move(inst));
            }
            pending_events_.erase(keep, pending_events_.end());
        }

        bool any_immediate = false;
        int fires = 0;
        std::vector<char> written_species(static_cast<std::size_t>(ns_), 0);
        auto event_reads_written = [&](int ei) -> bool {
            for (int sp : trigger_reads_[static_cast<std::size_t>(ei)]) {
                if (sp >= 0 && sp < ns_ && written_species[static_cast<std::size_t>(sp)] != 0)
                    return true;
            }
            return false;
        };

        auto eval_pri = [&](const ExecInstance &inst) -> double {
            const auto &ev = events[static_cast<std::size_t>(inst.event_idx)];
            const double p = (ev.priority_expr_idx >= 0) ? eval.evaluate(ev.priority_expr_idx)
                                                         : static_cast<double>(ev.priority);
            if (std::isnan(p))
                throw std::runtime_error("event '" + ev.id +
                                         "' has a priority that is NaN at t=" + diag_number(t_now) +
                                         "; an event priority must be a number");
            return p;
        };

        while (true) {
            if (queue.size() > 256)
                queue.erase(std::remove_if(queue.begin(), queue.end(),
                                           [](const ExecInstance &inst) { return inst.done; }),
                            queue.end());
            bool jump_left = false;
            if (model_has_size_jumps_) {
                jump_left = std::any_of(queue.begin(), queue.end(), [&](const ExecInstance &inst) {
                    return !inst.done && !events[static_cast<std::size_t>(inst.event_idx)]
                                              .size_jump_compartment.empty();
                });
                if (!jump_left) {
                    for (auto &inst : queue) {
                        if (inst.done || !inst.awaits_jumps)
                            continue;
                        inst = make_instance(inst.event_idx, inst.armed_by, inst.is_cascade);
                    }
                }
            }
            std::vector<char> waits;
            if (jump_left && jumps_have_followers_) {
                waits.assign(queue.size(), 0);
                bool any_free = false;
                for (std::size_t k = 0; k < queue.size(); ++k) {
                    if (queue[k].done || events[static_cast<std::size_t>(queue[k].event_idx)]
                                             .size_jump_compartment.empty())
                        continue;
                    for (std::size_t m = 0; m < queue.size() && waits[k] == 0; ++m) {
                        if (m != k && !queue[m].done &&
                            follows_into(queue[k].event_idx, queue[m].event_idx))
                            waits[k] = 1;
                    }
                    any_free = any_free || waits[k] == 0;
                }
                if (!any_free)
                    waits.clear();
            }

            double best_pri = 0.0;
            std::vector<std::size_t> ties;
            for (std::size_t k = 0; k < queue.size(); ++k) {
                if (queue[k].done)
                    continue;
                if (jump_left && events[static_cast<std::size_t>(queue[k].event_idx)]
                                     .size_jump_compartment.empty())
                    continue;
                if (!waits.empty() && waits[k] != 0)
                    continue;
                const double pk = eval_pri(queue[k]);
                if (ties.empty() || pk > best_pri) {
                    best_pri = pk;
                    ties.clear();
                    ties.push_back(k);
                } else if (pk == best_pri) {
                    ties.push_back(k);
                }
            }
            if (ties.empty()) {
                bool queued_held = false;
                for (const auto &pair : held_strict) {
                    const int ei = pair.first;
                    const auto hi = static_cast<std::size_t>(ei);
                    if (held[hi] == 0 || !prev[hi])
                        continue;
                    held[hi] = 0;
                    if (sens_active_ && fire_records != nullptr && !fire_records->empty()) {
                        std::vector<char> w_sub(static_cast<std::size_t>(ns_), 0);
                        for (const auto &fr : *fire_records)
                            for (const auto &asg :
                                 events[static_cast<std::size_t>(fr.event_idx)].assignments)
                                if (asg.first >= 0 && asg.first < ns_)
                                    w_sub[static_cast<std::size_t>(asg.first)] = 1;
                        bool touches = false;
                        const Event &hev = events[hi];
                        auto reads_w = [&](int expr) {
                            std::vector<int> rds;
                            model.expression_support(expr, &rds, nullptr);
                            return std::any_of(rds.begin(), rds.end(), [&](int sp) {
                                return sp >= 0 && sp < ns_ &&
                                       w_sub[static_cast<std::size_t>(sp)] != 0;
                            });
                        };
                        for (std::size_t a = 0; a < hev.assignments.size(); ++a) {
                            const auto &asg = hev.assignments[a];
                            touches = touches || (asg.first >= 0 && asg.first < ns_ &&
                                                  w_sub[static_cast<std::size_t>(asg.first)] != 0);
                            touches = touches || reads_w(asg.second);
                            if (a < hev.assignment_rescale_size_expr.size() &&
                                hev.assignment_rescale_size_expr[a] >= 0)
                                touches = touches || reads_w(hev.assignment_rescale_size_expr[a]);
                        }
                        if (touches) {
                            const int twin = pair.second;
                            auto id_of = [&](int e) {
                                return events[static_cast<std::size_t>(e)].id.empty()
                                           ? std::to_string(e)
                                           : events[static_cast<std::size_t>(e)].id;
                            };
                            throw SensitivityUnsupported(
                                "Forward sensitivity (held engine): strict event '" + id_of(ei) +
                                "' and non-strict twin '" + id_of(twin) +
                                "' on the same residual turn true together on its crossing at t=" +
                                diag_number(t_now) + ". The run triggers '" + id_of(ei) +
                                "' only once events of that instant have executed, and '" +
                                id_of(ei) +
                                "' reads or writes a species they wrote: a second state jump at "
                                "the same instant, which bngsim has no sensitivity jump to compose "
                                "with the first. Separate the thresholds, or drop sensitivities "
                                "for this run.");
                        }
                    }
                    // Its jump follows those of the events that have executed.
                    std::optional<std::size_t> after;
                    if (fire_records != nullptr && !fire_records->empty())
                        after = fire_records->size() - 1;
                    queue.push_back(make_instance(ei, after, /*is_cascade=*/after.has_value()));
                    queued_held = true;
                }
                held_strict.clear();
                if (queued_held)
                    continue;
                break;
            }

            const bool unprioritised = std::all_of(ties.begin(), ties.end(), [&](std::size_t idx) {
                const auto &ev = events[static_cast<std::size_t>(queue[idx].event_idx)];
                return ev.priority_expr_idx < 0 && ev.priority == 0;
            });
            const bool immediate_tied = std::any_of(
                ties.begin(), ties.end(), [&](std::size_t idx) { return !queue[idx].from_delay; });
            bool delayed_in_draw = unprioritised && immediate_tied;
            ties.erase(std::remove_if(ties.begin(), ties.end(),
                                      [&](std::size_t idx) {
                                          if (!queue[idx].from_delay)
                                              return false;
                                          const bool drop = delayed_in_draw;
                                          delayed_in_draw = true;
                                          return drop;
                                      }),
                       ties.end());
            std::size_t k = ties[0];
            if (ties.size() > 1) {
                std::uniform_int_distribution<std::size_t> pick(0, ties.size() - 1);
                k = ties[pick(event_rng_)];
            }
            queue[k].done = true;

            if (++fires > CASCADE_LIMIT) {
                throw std::runtime_error(
                    "Event cascade exceeded CASCADE_LIMIT at t=" + std::to_string(t_now) +
                    " (same-instant events appear to arm each other in an algebraic loop).");
            }
            if (queue[k].stood_down)
                continue;

            const int fired_ei = queue[k].event_idx;
            const auto &ev = events[static_cast<std::size_t>(fired_ei)];
            const double delay_now = queue[k].delay;

            // A delayed, non-persistent execution is applied only where its
            // trigger still holds; one the schedule places is read as off
            // its stops (issue #2383).
            if (queue[k].from_delay && !ev.persistent) {
                const auto uf = static_cast<std::size_t>(fired_ei);
                const bool still = event_is_scheduled_[uf]
                                       ? read_scheduled_trigger(fired_ei, t_now, x, prev[uf])
                                       : read_trigger_raw(fired_ei, t_now);
                if (!still)
                    continue;
            }

            if (delay_now > 0.0) {
                if (sens_active_) {
                    const std::string id = ev.id.empty() ? std::to_string(fired_ei) : ev.id;
                    throw SensitivityUnsupported(
                        "Forward sensitivity (held engine): event '" + id + "' fired at t=" +
                        diag_number(t_now) + " with delay " + diag_number(delay_now) +
                        " during a forward-sensitivity run; delayed event sensitivities are not "
                        "yet supported on the held engine.");
                }
                const double apply_t = t_now + delay_now;
                if (!(apply_t > t_now)) {
                    // Delay rounds to zero at t_now: drain in this same batch.
                    ExecInstance inst;
                    inst.event_idx = fired_ei;
                    if (ev.use_values_from_trigger_time)
                        inst.snapshot_vals = queue[k].snapshot_vals;
                    inst.delay = 0.0;
                    inst.from_delay = true;
                    queue.push_back(std::move(inst));
                    continue;
                }
                PendingEvent pe;
                pe.event_idx = fired_ei;
                pe.apply_time = apply_t;
                if (ev.use_values_from_trigger_time)
                    pe.frozen_values = queue[k].snapshot_vals;
                pending_changed_ = true;
                pending_events_.push_back(std::move(pe));
                continue;
            }

            const auto &assigns = ev.assignments;
            std::vector<double> nv(assigns.size());
            if (queue[k].from_delay) {
                const bool use_frozen = !queue[k].snapshot_vals.empty();
                for (std::size_t a = 0; a < assigns.size(); ++a) {
                    const bool ode_only =
                        a < ev.assignment_ode_only.size() && ev.assignment_ode_only[a];
                    nv[a] = (use_frozen && !ode_only) ? queue[k].snapshot_vals[a]
                                                      : eval.evaluate(assigns[a].second);
                }
            } else if (ev.use_values_from_trigger_time) {
                nv = queue[k].snapshot_vals;
            } else {
                for (std::size_t a = 0; a < assigns.size(); ++a)
                    nv[a] = eval.evaluate(assigns[a].second);
            }
            if (!queue[k].jump_bases.empty()) {
                for (std::size_t a = 0; a < assigns.size(); ++a) {
                    const double was = queue[k].jump_bases[a];
                    const double now = x[assigns[a].first];
                    if (!is_resize_rescale(ev, a) && now != was && was != 0.0)
                        nv[a] = now * (nv[a] / was);
                }
            }
            const bool any_held_now =
                t_now < start_hold_end_ &&
                std::find(start_hold.begin(), start_hold.end(), 1) != start_hold.end();
            if (any_held_now) {
                for (int ei = 0; ei < n_events_; ++ei) {
                    if (start_hold[static_cast<std::size_t>(ei)] != 0)
                        held_residual[static_cast<std::size_t>(ei)] = residual_now(ei);
                }
            }

            std::vector<double> x_before_write;
            std::vector<double> b_before_write;
            if (fire_records != nullptr) {
                x_before_write.assign(x, x + ns_);
                if (branches_ != nullptr)
                    b_before_write = *branches_;
            }
            write_event_values(ev, nv, t_now, x, fired_ei, on_after_fire);
            for (const auto &asg : assigns) {
                if (asg.first >= 0 && asg.first < ns_)
                    written_species[static_cast<std::size_t>(asg.first)] = 1;
            }
            any_immediate = true;
            fired_events.push_back(fired_ei);
            std::optional<std::size_t> cur_fire_place;
            if (fire_records != nullptr) {
                held::HeldEventFireInfo info;
                info.event_idx = fired_ei;
                info.from_trigger_time = ev.use_values_from_trigger_time;
                info.armed_by = queue[k].armed_by;
                info.read_after = queue[k].read_after;
                info.is_cascade = queue[k].is_cascade;
                // A priority worked out from an expression is read again after each fire, and
                // can rise with what one writes: the record holds the order to constant ones.
                if (ev.priority_expr_idx < 0 && ev.priority != 0)
                    info.priority = best_pri;
                info.x_at_read =
                    ev.use_values_from_trigger_time ? queue[k].x_at_trigger : x_before_write;
                info.b_at_read =
                    ev.use_values_from_trigger_time ? queue[k].b_at_trigger : b_before_write;
                info.values = nv;
                cur_fire_place = fire_records->size();
                fire_records->push_back(std::move(info));
            }

            // Refresh observables, functions, and rateOf before G7 step 4.
            impl_.sync_model_at(t_now, x, ns_);
            if (on_after_fire) {
                on_after_fire(fired_ei);
                impl_.sync_model_at(t_now, x, ns_);
            }

            // Queues an event this fire released: it reads what this one wrote, so its jump
            // follows this one's.
            const auto arm = [&](int ei, bool awaits_jumps) {
                if (awaits_jumps) {
                    ExecInstance inst;
                    inst.event_idx = ei;
                    inst.delay = 0.0;
                    inst.awaits_jumps = true;
                    inst.armed_by = cur_fire_place;
                    inst.is_cascade = true;
                    queue.push_back(std::move(inst));
                } else {
                    queue.push_back(make_instance(ei, cur_fire_place, /*is_cascade=*/true));
                }
            };

            // Re-check every trigger against `prev` for same-instant cascades
            // and non-persistent cancellations.
            for (int ei = 0; ei < n_events_; ++ei) {
                const auto ui = static_cast<std::size_t>(ei);
                if (t_now < trigger_changed_at[ui])
                    continue;
                if (start_hold[ui] != 0 && t_now < start_hold_end_ &&
                    residual_now(ei) != held_residual[ui]) {
                    start_hold[ui] = 0;
                    flat_start[ui] = 0;
                }
                if (crossing_override_[ui] != 0 && eval_er_residual(ei) != crossing_g0_[ui])
                    crossing_override_[ui] = 0;

                const HeldEventStop *st = sched_by_ev[ui];
                bool now_true = false;
                if (event_is_scheduled_[ui]) {
                    // Where the batch wrote its clocks, or off its stops how
                    // fast they run, a clock a rounding short of a crossing
                    // taken, as integrated or as set, holds it (issue #2383).
                    // Its crossings are the schedule's elsewhere.
                    now_true = prev[ui];
                    if (event_reads_written(ei) || (st == nullptr && moves_trigger(fired_ei, ei)))
                        now_true = read_scheduled_trigger(ei, t_now, x, prev[ui]);
                } else if (st != nullptr && st->reads_state && st->strict && !st->touch) {
                    now_true = kept(ei, read_trigger_at_t_plus(ei, t_now, x), prev[ui]);
                } else if (crossing_override_[ui] != 0) {
                    now_true = (crossing_override_[ui] > 0);
                } else {
                    now_true = kept(ei, read_trigger_raw(ei, t_now), prev[ui]);
                }
                const bool was = prev[ui];
                const bool followed = now_true && !was && jumps_have_followers_ &&
                                      !events[ui].size_jump_compartment.empty() &&
                                      follows_into(fired_ei, ei);
                if (now_true && !was && event_dormant[ui] == 0 && !followed) {
                    arm(ei, !ev.size_jump_compartment.empty() &&
                                events[ui].size_jump_compartment.empty());
                } else if (!now_true && was) {
                    for (auto &inst : queue) {
                        if (!inst.done && inst.awaits_jumps && inst.event_idx == ei)
                            inst.done = true;
                    }
                    if (!events[ui].persistent) {
                        for (auto &inst : queue) {
                            if (!inst.done && inst.event_idx == ei)
                                inst.done = true;
                        }
                        drop_pending_of(ei);
                    }
                }
                if (!held.empty() && held[ui] != 0) {
                    if (now_true != was) {
                        held[ui] = 0;
                    } else if (now_true && residual_now(ei) != held_at[ui]) {
                        held[ui] = 0;
                        arm(ei, !ev.size_jump_compartment.empty());
                    }
                }
                prev[ui] = now_true;
            }
        }

        // Settle trigger baselines.
        for (int ei = 0; ei < n_events_; ++ei) {
            const auto ui = static_cast<std::size_t>(ei);
            if (trigger_was_true[ui] != prev[ui])
                trigger_changed_at[ui] = t_now;
            if (trigger_was_true[ui] && !prev[ui])
                fell_in_batch_at[ui] = t_now;
            trigger_was_true[ui] = prev[ui];
        }
        // Equality-triggered rooted events re-arm immediately if crossing cleanly through 0.
        if (roots_ != nullptr) {
            for (const auto &er : roots_->event_roots) {
                if (!er.is_equality || er.event_idx < 0 || er.event_idx >= n_events_)
                    continue;
                const auto ui = static_cast<std::size_t>(er.event_idx);
                if (trigger_was_true[ui] && eval_er_residual(er.event_idx) == 0.0) {
                    f_probe.clear();
                    if (eval_er_gdot(er.event_idx) != 0.0)
                        trigger_was_true[ui] = false;
                }
            }
        }

        // D6 chatter guard (GH #95) and Zeno guard (#1158).
        if (any_immediate && !firing_in.empty()) {
            bool subtol = true;
            for (int si = 0; si < ns_; ++si) {
                const double atol_si =
                    atol_v_.empty() ? atol_ : atol_v_[static_cast<std::size_t>(si)];
                if (std::fabs(x[si] - chatter_y_before[static_cast<std::size_t>(si)]) >
                    atol_si + rtol_ * std::fabs(x[si])) {
                    subtol = false;
                    break;
                }
            }
            const double horizon = t_end_ - t_start_;
            const double time_eps =
                1e-6 * std::max(std::fabs(t_now), horizon > 0.0 ? horizon : 1.0);
            double rtol_band = root_tol;
            if (!(rtol_band > 0.0) && cvode_mem_ != nullptr) {
                sunrealtype h_now = 0.0;
                CVodeGetCurrentStep(cvode_mem_, &h_now);
                rtol_band = 100.0 * std::numeric_limits<double>::epsilon() *
                            (std::fabs(t_now) + std::fabs(static_cast<double>(h_now)));
            }
            const double min_step_band =
                2.0 * (std::nextafter(t_now, std::numeric_limits<double>::infinity()) - t_now);
            if (t_now - last_batch_time_ <= std::max(1.01 * rtol_band, min_step_band)) {
                for (int ei : firing_in)
                    same_instant_fired[static_cast<std::size_t>(ei)] = 1;
                if (++same_instant_batches_ > CASCADE_LIMIT) {
                    std::string ids;
                    int n_named = 0;
                    for (int ei = 0; ei < n_events_; ++ei) {
                        if (same_instant_fired[static_cast<std::size_t>(ei)] == 0)
                            continue;
                        if (n_named == 8) {
                            ids += ", ...";
                            break;
                        }
                        ids += (n_named++ ? ", '" : "'") + events[static_cast<std::size_t>(ei)].id +
                               "'";
                    }
                    throw std::runtime_error(
                        "Events fired " + std::to_string(CASCADE_LIMIT) +
                        " times in a row, each within CVODE's root tolerance of the last, "
                        "ending at t=" +
                        diag_number(t_now) + " (" + ids +
                        "): an assignment among them puts a trigger back where the flow makes it "
                        "true again at once, so they fire infinitely often at one instant (Zeno "
                        "behaviour) and the run has no continuation past it. Change the "
                        "assignment or the trigger so that the event leaves its trigger false "
                        "for a time, for example by moving the state past the threshold rather "
                        "than onto it.");
                }
            } else {
                same_instant_batches_ = 0;
                std::fill(same_instant_fired.begin(), same_instant_fired.end(), 0);
                for (int ei : firing_in)
                    same_instant_fired[static_cast<std::size_t>(ei)] = 1;
            }
            last_batch_time_ = t_now;
            for (int ei : firing_in) {
                const auto ui = static_cast<std::size_t>(ei);
                const double gap = t_now - event_last_fire_time[ui];
                event_last_fire_time[ui] = t_now;
                if (subtol && gap <= time_eps) {
                    if (++event_chatter_count[ui] >= CHATTER_LIMIT)
                        event_dormant[ui] = 1;
                } else {
                    event_chatter_count[ui] = 0;
                }
            }
        }

        return any_immediate;
    }

    void publish_carry(double final_t) {
        auto &model = impl_.model;
        NetworkModel::EventCarry carry;
        carry.valid = true;
        carry.t = final_t;
        carry.trigger.assign(trigger_was_true.begin(), trigger_was_true.end());
        for (auto &pe : pending_events_) {
            carry.pending.push_back(NetworkModel::CarriedEventExecution{
                pe.event_idx, pe.apply_time, std::move(pe.frozen_values)});
        }
        const bool continued = model.event_carry_for(t_start_, n_events_) != nullptr;
        model.publish_event_carry(std::move(carry), continued);
        impl_.held_clocks_carried = {final_t, steps_taken(), rate_at_crossing_};
    }

  private:
    struct PendingEvent {
        int event_idx = -1;
        double apply_time = 0.0;
        std::vector<double> frozen_values;
    };

    bool read_trigger_raw(int ei, double t) {
        const auto ui = static_cast<std::size_t>(ei);
        if (start_hold[ui] != 0 && t < start_hold_end_)
            return false;
        return impl_.model.evaluator().evaluate(impl_.model.events()[ui].trigger_expr_idx) > 0.5;
    }

    // What a trigger that reads the state, and holds `held`, holds now that it reads `raw`: `held`
    // where hold_triggers keeps it on that side.
    bool kept(int ei, bool raw, bool held) const {
        return !held_side_.empty() && held_side_[static_cast<std::size_t>(ei)] == int{held} ? held
                                                                                            : raw;
    }

    bool read_trigger_at_t_plus(int ei, double t, const double *x) {
        const auto ui = static_cast<std::size_t>(ei);
        if (start_hold[ui] != 0 && t < start_hold_end_)
            return false;
        const double t_plus = std::nextafter(t, std::numeric_limits<double>::infinity());
        impl_.sync_model_at(t_plus, x, ns_);
        const bool val =
            impl_.model.evaluator().evaluate(impl_.model.events()[ui].trigger_expr_idx) > 0.5;
        impl_.sync_model_at(t, x, ns_);
        return val;
    }

    // A trigger the schedule places (contract D7) read off the integrated
    // state at a continued leg's start, after a batch wrote what it reads,
    // and where a delayed, non-persistent execution is applied (issue #2383). It takes the value
    // read, as any trigger does, unless that value is the one before a crossing the schedule has
    // taken: its clocks stand short of the threshold by no more than the rounding of the steps
    // taken (`clock_reach`). Read as it stands, it would fall there, and rise again where a replan
    // from the integrated clock has it cross a little later, and fire twice. A clock past a
    // crossing still to come reads the value after it, and the trigger takes it there, as it did
    // before. A batch that sets a clock that close short of a threshold it has crossed sets it at
    // the threshold, as the run loop takes it where such a trigger rises again within one instant
    // (SBML 01798): the trigger holds there, and a delayed execution it armed is kept. A clock set
    // further off is read as set.
    bool read_scheduled_trigger(int ei, double t, const double *x, bool held) {
        const bool raw = read_trigger_raw(ei, t);
        if (raw == held || !short_of_taken_crossing(ei, t, x, held))
            return raw;
        return held;
    }

    // Whether the schedule has trigger `ei` turn a rounding error past the start `t0`. It is read
    // there, and stands at `t0` as the last leg left it: that leg took the crossing it ended on,
    // which this one's rounding places a little later, or ended a rounding error before it.
    bool turns_at_once(int ei, double t0) const {
        for (const HeldInstant &in : plan_.instants) {
            if (!one_switch_instant(in.t, t0) && in.t > plan_.start_over)
                return false;
            for (const HeldEventStop &st : in.event_stops)
                if (st.event_idx == ei && !st.touch)
                    return true;
        }
        return false;
    }

    // Each event's crossing at the instant its trigger is read at, or a rounding error after it, or
    // none.
    std::vector<const HeldEventStop *>
    stops_by_event(const std::vector<HeldEventStop> &stops) const {
        std::vector<const HeldEventStop *> by_event(static_cast<std::size_t>(n_events_), nullptr);
        for (const HeldEventStop &st : stops) {
            if (st.event_idx < 0 || st.event_idx >= n_events_)
                continue;
            const auto ui = static_cast<std::size_t>(st.event_idx);
            if (!st.to_come || (by_event[ui] == nullptr && event_is_scheduled_[ui]))
                by_event[ui] = &st;
        }
        return by_event;
    }

    // Whether `t` is the double after the time the triggers were last read at.
    bool just_after_last_read(double t) {
        before_last_read_at_ = std::exchange(last_read_at_, t);
        return t == std::nextafter(before_last_read_at_, std::numeric_limits<double>::infinity());
    }

    // An event found on its threshold takes the side past it, though the state may stand a
    // rounding error short. Read again a double later, where the time alone has moved on, it is
    // still on that side: read as it stands, it would fall there, and rise and fire once more.
    // A switch that has moved the threshold since has it read as it stands.
    template <class Residual>
    void keep_sides_taken(bool reads_again, double t, const double *x, const Residual &residual) {
        crossing_override_.resize(static_cast<std::size_t>(n_events_), 0);
        crossing_g0_.resize(static_cast<std::size_t>(n_events_), 0.0);
        for (int ei = 0; ei < n_events_; ++ei) {
            auto &side = crossing_override_[static_cast<std::size_t>(ei)];
            double &g0 = crossing_g0_[static_cast<std::size_t>(ei)];
            if (side != 0 && reads_again) {
                impl_.sync_model_at(before_last_read_at_, x, ns_);
                const bool unmoved = residual(ei) == g0;
                impl_.sync_model_at(t, x, ns_);
                g0 = residual(ei);
                if (unmoved)
                    continue;
            }
            side = 0;
        }
    }

    // The steps taken since the chain of runs this one goes on from began:
    // the earlier runs' (steps_before_), and this one's so far.
    long int steps_taken() const {
        long int open_steps = 0;
        if (cvode_mem_ != nullptr)
            CVodeGetNumSteps(cvode_mem_, &open_steps);
        return steps_before_ + impl_.closed_segments.steps + open_steps;
    }

    // How far, in time, a clock at `xc` moving at `rate` can stand from where
    // the schedule has it. A counter clock's rate is constant between the
    // schedule's stops, so the solver integrates it exactly but for
    // rounding: each step rounds the clock by a double or so of its size,
    // and the time by one of the time's. The measured drift is a quarter of
    // a double a step at most, so two a step bound it. No less than one
    // instant's rounding. A clock integrated beside a fast species takes
    // many steps and can stand hundreds to tens of thousands of doubles off
    // the schedule, not a few. One counting up to 0 from -1000 has passed
    // through doubles of 1000, and the time it took is as large: the time's
    // doubles cover them (issue #2383).
    double clock_reach(double xc, double rate, double t) const {
        const double steps = std::max(kSwitchInstantUlps, 2.0 * static_cast<double>(steps_taken()));
        const double t_size = std::max(std::fabs(t), std::fabs(t_start_));
        return steps * std::numeric_limits<double>::epsilon() *
               (std::max(std::fabs(xc), 1.0) / std::fabs(rate) + t_size);
    }

    // Whether event `ei`'s trigger reads `held` with the clocks it reads
    // carried on along their rates, at the same time `t`, as far as the first
    // of them reaches: a clock behind the schedule is short of a crossing
    // taken, and reads `held` there; one ahead of it is past a crossing still
    // to come, and does not. A clock that has stopped since the schedule took
    // the trigger's last crossing (an event set its rate to 0 there) stands
    // as short of it as where it stopped, and is carried on along the rate it
    // had at that crossing. One with no rate now and none recorded (a counter
    // events set, a species nothing moves) stands where it was set, and is
    // read as it stands. False where no clock is carried.
    bool short_of_taken_crossing(int ei, double t, const double *x, bool held) {
        const auto ui = static_cast<std::size_t>(ei);
        auto &model = impl_.model;
        const auto &support = trigger_species_support_[ui];
        const auto &at_crossing = rate_at_crossing_[ui];
        if (reads_a_moving_species_[ui] == 0)
            return false;
        std::vector<double> f(static_cast<std::size_t>(ns_), 0.0);
        model.compute_derivs(t, x, f.data());
        double dt = std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < support.size(); ++k) {
            const int sp = support[k];
            if (sp < 0 || sp >= ns_)
                continue;
            auto &rate = f[static_cast<std::size_t>(sp)];
            if (rate == 0.0 && k < at_crossing.size())
                rate = at_crossing[k];
            if (rate == 0.0 || !std::isfinite(rate))
                continue;
            dt = std::min(dt, clock_reach(x[sp], rate, t));
        }
        if (!std::isfinite(dt) || !(dt > 0.0)) {
            impl_.sync_model_at(t, x, ns_);
            return false;
        }
        std::vector<double> xs(x, x + ns_);
        for (int sp : support) {
            if (sp >= 0 && sp < ns_ && std::isfinite(f[static_cast<std::size_t>(sp)]))
                xs[static_cast<std::size_t>(sp)] += dt * f[static_cast<std::size_t>(sp)];
        }
        impl_.sync_model_at(t, xs.data(), ns_);
        const bool reads_held =
            (model.evaluator().evaluate(model.events()[ui].trigger_expr_idx) > 0.5) == held;
        impl_.sync_model_at(t, x, ns_);
        return reads_held;
    }

    double residual_now(int ei) {
        const int gidx = impl_.model.event_trigger_residual_expr(ei);
        return gidx >= 0 ? impl_.model.evaluator().evaluate(gidx) : 0.0;
    }

    void drop_pending_of(int ei) {
        pending_changed_ = true;
        pending_events_.erase(
            std::remove_if(pending_events_.begin(), pending_events_.end(),
                           [ei](const PendingEvent &pe) { return pe.event_idx == ei; }),
            pending_events_.end());
    }

    bool follows_into(int a, int b) const {
        if (!jumps_have_followers_ || a < 0 || a >= n_events_)
            return false;
        const auto &v = jump_follows_[static_cast<std::size_t>(a)];
        return std::find(v.begin(), v.end(), b) != v.end();
    }

    void write_event_values(const Event &ev, std::vector<double> &nv, double t_now, double *x,
                            int fired_ei, const std::function<void(int)> &on_after_fire) {
        auto &model = impl_.model;
        auto &eval = model.evaluator();
        auto &sp_vec = const_cast<std::vector<Species> &>(model.species());
        const auto &assigns = ev.assignments;
        std::vector<std::pair<std::size_t, double>> rescales;
        for (std::size_t a = 0; a < assigns.size(); ++a) {
            if (!is_resize_rescale(ev, a))
                continue;
            const int b = ev.assignment_rescale_base[a];
            const double base = b >= 0 ? nv[static_cast<std::size_t>(b)] : x[assigns[a].first];
            rescales.emplace_back(a, base * eval.evaluate(ev.assignment_rescale_size_expr[a]));
        }
        for (std::size_t a = 0; a < assigns.size(); ++a) {
            if (is_resize_rescale(ev, a))
                continue;
            const int sp_idx0 = assigns[a].first;
            x[sp_idx0] = nv[a];
            sp_vec[static_cast<std::size_t>(sp_idx0)].concentration = nv[a];
        }
        if (rescales.empty())
            return;
        auto refresh_for_size = [&]() {
            model.update_observables(x);
            model.evaluate_functions(t_now);
            if (on_after_fire) {
                on_after_fire(fired_ei);
                model.update_observables(x);
                model.evaluate_functions(t_now);
            }
        };
        refresh_for_size();
        const auto *exprtk = dynamic_cast<const ExprTkEvaluator *>(&eval);
        int size_read = -1;
        for (const auto &[a, num] : rescales) {
            const int size_expr = ev.assignment_rescale_size_expr[a];
            if (size_read >= 0 && size_expr != size_read &&
                (exprtk == nullptr ||
                 exprtk->preprocessed_expr(size_expr) != exprtk->preprocessed_expr(size_read))) {
                refresh_for_size();
            }
            size_read = size_expr;
            const double size = eval.evaluate(size_expr);
            if (num != 0.0 && !(std::isfinite(size) && size != 0.0)) {
                const std::string id = ev.id.empty() ? std::string("?") : ev.id;
                throw std::runtime_error(
                    "event '" + id + "' at t=" + diag_number(t_now) + " resizes a compartment to " +
                    diag_number(size) +
                    " while a species in it holds a nonzero amount, whose concentration is "
                    "then undefined");
            }
            const double v = num == 0.0 ? 0.0 : num / size;
            const int sp_idx0 = assigns[a].first;
            x[sp_idx0] = v;
            sp_vec[static_cast<std::size_t>(sp_idx0)].concentration = v;
            nv[a] = v;
        }
    }

    Impl &impl_;
    void *cvode_mem_ = nullptr;
    SUNContext ctx_ = nullptr;
    const HeldPlan &plan_;
    long int steps_before_ = 0;
    double t_start_;
    double t_end_;
    double rtol_;
    double atol_;
    const std::vector<double> &atol_v_;
    int ns_;
    int n_events_;
    bool sens_active_ = false;
    const std::vector<double> *branches_ = nullptr;
    std::mt19937_64 event_rng_;
    // A draw in an event assignment takes its number from event_rng_, as on
    // run()'s loop (issue #2351), for as long as this runtime lives: the
    // whole of a held run, plain or with columns. Declared after event_rng_,
    // so it is bound to a stream that exists and let go before the stream is.
    EventRngBinding draw_binding_;
    std::vector<bool> trigger_was_true;
    std::vector<double> trigger_changed_at;
    // Where each trigger last fell on what a batch of events wrote, or at a
    // leg's start from where the last leg left it, not on a crossing of its
    // own (-inf where it has not).
    std::vector<double> fell_in_batch_at;
    std::vector<char> start_hold;
    std::vector<char> flat_start;
    std::vector<double> held_residual;
    double start_hold_end_ = 0.0;
    std::vector<char> event_dormant;
    std::vector<double> event_last_fire_time;
    std::vector<int> event_chatter_count;
    long same_instant_batches_ = 0;
    double last_read_at_ = -std::numeric_limits<double>::infinity();
    double before_last_read_at_ = -std::numeric_limits<double>::infinity();
    std::vector<signed char> held_side_; // Host::hold_triggers
    // Per event, the side of its threshold the last read took for it (0: as read), and what its
    // residual was there.
    std::vector<signed char> crossing_override_;
    std::vector<double> crossing_g0_;
    double last_batch_time_ = -std::numeric_limits<double>::infinity();
    std::vector<char> same_instant_fired;
    std::vector<char> scheduled_touch_active;
    std::vector<double> scheduled_touch_t;
    std::vector<PendingEvent> pending_events_;
    mutable bool pending_changed_ = true;
    mutable double cached_earliest_pending_ = std::numeric_limits<double>::infinity();
    bool model_has_size_jumps_ = false;
    bool jumps_have_followers_ = false;
    std::vector<std::vector<int>> jump_follows_;
    std::vector<std::vector<int>> trigger_species_support_;
    // Per event, every species its trigger reads, through a held switch too.
    std::vector<std::vector<int>> trigger_reads_;
    // Per event, the rates of the clocks it reads (trigger_species_support_'s
    // order) where the schedule last took its trigger's crossing; empty
    // until it has (issue #2383).
    std::vector<std::vector<double>> rate_at_crossing_;
    // Per event, whether its trigger reads a species some reaction changes.
    std::vector<char> reads_a_moving_species_;
    std::vector<int> event_to_root_idx_;
    std::vector<bool> event_moves_sched_;
    std::vector<bool> event_is_scheduled_;
    HeldRootRuntime *roots_ = nullptr;
};

} // namespace bngsim
