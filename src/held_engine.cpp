// bngsim/src/held_engine.cpp — the held engine's run loop (issues #2052, #2055)
//
// See held_engine.hpp. What it owes, by the contract's numbers
// (docs/development/integrator-contract.md):
//
// * G1: a branch holds between instants and located crossings. The loop sets a
//   slot only at an instant of its plan or at a located root.
// * G2: a time or clock crossing is a stop hit exactly. The integrator never
//   steps past the next stop, and returns on it at the double the plan gives.
// * G3: a state crossing (or D11 (a) time root) is located by the integrator's
//   root finder or D14's step screen, and the run restarts at (t*, x(t*)) with
//   x⁺ = x⁻ to the bit.
// * G4: the run restarts exactly at (t*, x(t*)), on the new branches, and the
//   restart takes its first step. It restarts at a smooth pulse's stop too,
//   where no branch flips, as the previous engine does (#1286).
// * G6, D1: a row asked at t reports the solution at t, and a row exactly on
//   an instant the state and columns after it (D1 (a)): the instants at or
//   before a row are applied before the row is recorded. It reads a switch
//   that crosses there as its condition gives it at that instant, which can be
//   the side before (HeldInstant::row_flips, D1 as revised for #2056).
// * G7: the flips of one instant are one batch. What may end the run (Ends) is
//   asked once the batch is done, of the state it leaves (D18).
// * G9, D13, D16: a state on its surface (at the start, at a located crossing,
//   or parked when another switch flips) is classified by G9's rule using
//   crossing::side_on_surface (with flow term scales for balanced one-species
//   flows). Coupled switches located together are classified jointly; more than
//   one valid solution without the written branch holding is refused by name
//   (solver.branch_not_unique, D16).
// * G8: where both flows point into the surface a plain run slides along it
//   (held::Slides); a run with columns is refused by name (D4).
// * G10, D6: crossings of one switch that never end are refused by name
//   (solver.chattering, held_guard.hpp).
// * D2 (a): two instants a double apart are two instants, the second applied
//   with no step, so the solver's refusal of a step that short (CVODES'
//   CV_TOO_CLOSE) never reaches the caller. A row within the solver's roundoff
//   of the start or of a restart is owed the same way (#1646).
// * D8: a right-hand side that is not finite on the branches just set is
//   refused by name, never handed to the solver, the columns' as well as the
//   state's. A column whose right-hand side alone is not finite at a restart,
//   while the column and the flows are, starts from it read a small step
//   along the flows, inside the branches (#2377, columns_inside).
// * G5, with the columns: at an instant they jump by crossing::batch_jump,
//   s⁺ = s⁻ + (f⁻ − f⁺)·τ, reading the flows on either side and the plan's τ
//   alone.

#include "held_engine.hpp"

#include "bngsim/types.hpp"
#include "held_columns_batch.hpp"
#include "held_loop.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

namespace bngsim::held {

RunEnd run(Integrator &integ, Host &host, const HeldPlan &plan, const std::vector<double> &t_out,
           Ends *ends, const std::vector<double> *before_jump) {
    return t_out.empty() ? RunEnd{} : Loop(integ, host, plan, t_out, ends, before_jump).run();
}

Loop::Loop(Integrator &integ, Host &host, const HeldPlan &plan, const std::vector<double> &t_out,
           Ends *ends, const std::vector<double> *before_jump)
    : integ(integ), host(host), plan(plan), t_out(t_out), t0(t_out.front()), t_last(t_out.back()),
      t_plan(std::max(t_last, plan.t_end)), t_span((t_last > t0) ? (t_last - t0) : 1.0),
      n(integ.size()), nc(integ.columns()), has_roots(host.n_roots() > 0),
      has_events(host.n_events() > 0), ends(ends), sched(plan, t0),
      as_written(integ, host, plan, sched, t0), guard(integ, host, plan, t_span),
      f(static_cast<std::size_t>(n)),
      fs(static_cast<std::size_t>(n) * static_cast<std::size_t>(nc)), began_at(t0),
      start_jumps(plan.start_jumps), before_last_jump(before_jump), t_prev_row(t0), t_arrived(t0) {}

RunEnd Loop::run() {
    start();
    RunEnd at{0, t0};
    as_written.row(0, t0);
    bool done = ends != nullptr && ends->on_row(0, t0);
    jump_at_start(); // where the run ends on that row too: a run may go on from it
    for (std::size_t i = 1; i < t_out.size() && !done; ++i) {
        host.tick();
        const double tout = t_out[i];
        if (has_roots || has_events)
            go_by_crossings(tout);
        else
            go_by_stops(tout);
        at.row = static_cast<int>(i);
        at.t = ended_at.value_or(tout);
        refuse_columns_off_corners(at.t);
        as_written.row(at.row, at.t);
        done = (ends != nullptr && ends->on_row(at.row, at.t)) || ended_at;
    }
    if (nc > 0)
        say_last_jump(at);
    return at;
}

// The run stays on a corner from one instant to the next, or to the row it ends on, for off it the
// flow would have to begin with no cause (see held_hypot_corner.hpp). So the state it comes to each
// of them with tells of the stretch before.
void Loop::refuse_columns_off_corners(double t) {
    if (nc == 0 || host.one_instant(t_arrived, t))
        return;
    t_arrived = t;
    host.columns().refuse_columns_off_corners(t, t - t0, integ.state(), integ.sensitivities());
}

void Loop::note_jump(double t, bool alone, const std::vector<double> &before) {
    const bool another = host.one_instant(last_jump.t, t); // one instant, and two jumps
    last_jump.alone = alone && !another;
    last_jump.t = t;
    last_jump.before = last_jump.alone ? before : std::vector<double>{};
}

void Loop::say_last_jump(RunEnd &at) const {
    if (host.one_instant(last_jump.t, at.t)) {
        at.knows_jump = last_jump.alone;
        at.before_jump = last_jump.before;
    } else if (plan.goes_on && at.t == t0) { // still where the last run ended
        at.knows_jump = before_last_jump != nullptr;
        if (at.knows_jump)
            at.before_jump = *before_last_jump;
    } else {
        at.knows_jump = true;
    }
}

bool Loop::ends_at(double t, double tout) {
    if (ends == nullptr || !(t < tout) || !ends->between_rows(t, integ.state()))
        return false;
    ended_at = t;
    return true;
}

void Loop::go_by_stops(double tout) {
    for (; sched.has_next() && sched.peek()->t <= tout; sched.advance()) {
        host.tick();
        const Stop s = sched.next();
        as_written.took(s.instant.get());
        if (integ.too_close(s.t)) {
            host.in_band(integ.time(), s.t, integ.state());
        } else if (integ.advance(s.t, s.t).outcome == AdvanceOutcome::Stopped) {
            ended_at = integ.time();
            return;
        }
        apply_at(s.t, &s, {}, 0.0);
        if (ends_at(s.t, tout))
            return;
    }
    if (tout == integ.time())
        return;
    if (integ.too_close(tout))
        host.in_band(integ.time(), tout, integ.state());
    else if (integ.advance(tout, sched.next_time()).outcome == AdvanceOutcome::Stopped)
        ended_at = integ.time();
}

void Loop::go_by_crossings(double tout) {
    do {
        while (!go_on(tout)) {
        }
    } while (!ended_at && take_timers_at_the_row(tout));
    const double t = ended_at.value_or(tout);
    if (has_events) {
        host.on_event_step(t, integ.state());
        host.on_event_advance(t, integ.state(), /*at_output=*/true);
    }
    host.lift_surfaces(t, integ.state());
    unless_closing_in(t, [&] {
        host.check_rest(t, t_prev_row, ended_at.value_or(t_last), integ.state(),
                        /*from_root=*/false, {});
    });
    t_prev_row = t;
}

bool Loop::go_on(double tout) {
    host.tick();
    leave_timers_past_the_row(tout);
    const double pending = next_event_time();
    const double next_stop = std::min(sched.next_time(), pending);
    const double target = std::min(tout, next_stop);
    AdvanceResult found;
    // What is read again just past an instant is read at the state there, and so is a timer that
    // turns there but for its rounding.
    const auto same_state = [&] {
        return target != tout && integ.where_it_restarted(target) &&
               (target == as_written.read_again_at() || timers_turn_here());
    };
    if (integ.time() == target) {
        // Already there.
    } else if (integ.too_close(target) || same_state()) {
        if (target == tout || (target != just_after(integ.time()) && !timers_turn_here()))
            host.in_band(integ.time(), target, integ.state());
    } else {
        found = integ.advance(tout, next_stop);
        if (found.outcome == AdvanceOutcome::Step) {
            if (has_events)
                host.on_event_step(integ.time(), integ.state());
            return false;
        }
        if (found.outcome == AdvanceOutcome::Stopped) {
            ended_at = integ.time();
            return true;
        }
        if (has_events)
            host.on_event_advance(integ.time(), integ.state(), /*at_output=*/false);
    }
    const bool at_root = found.outcome == AdvanceOutcome::Root;
    const double t = at_root ? integ.time() : target;
    if (!at_root && sched.next_time() != t && !(pending <= t))
        return true; // the row, with nothing else at it
    if (at_root)
        apply(t, found.hits, found.root_tol);
    else
        apply(t, {}, 0.0);
    // Two at one time are one batch to a condition.
    if (!(sched.next_time() > t && next_event_time() > t))
        return false;
    return t == tout || ends_at(t, tout);
}

bool Loop::take_timers_at_the_row(double tout) {
    // A trigger that turns a double past its own crossing (`time > 24`) follows the row.
    const auto on_the_row = [](const HeldEventStop &st) {
        return !st.past_timer && !st.moved_from_crossing;
    };
    for (const Stop *at = sched.peek(); beside(at, tout); at = sched.after(at->t)) {
        if (at->instant == nullptr)
            continue;
        const std::vector<HeldEventStop> &stops = at->instant->event_stops;
        if (std::any_of(stops.begin(), stops.end(), [&](const HeldEventStop &st) {
                return st.on_timer && turns_at_the_row(st, tout);
            })) {
            sched.move(at->t, tout, on_the_row, /*switches=*/true);
            return true;
        }
    }
    return false;
}

void Loop::leave_timers_past_the_row(double tout) {
    const Stop *next = sched.peek();
    if (!beside(next, tout) || next->t > tout || next->instant == nullptr)
        return;
    std::vector<int> late;
    for (const HeldEventStop &st : next->instant->event_stops) {
        if (st.past_timer && turns_at_the_row(st, tout) && !turns_at_the_row(st, t_prev_row))
            late.push_back(st.event_idx);
        else if (st.moved_from_crossing || st.reads_state)
            return; // it may read the same timer, and the two fire as one batch
    }
    // So may an event the plan has no stop of, which reads the timer from a switch turned here.
    const auto scheduled = [](const HeldEventMeta &meta) { return meta.is_scheduled; };
    if (late.empty() || (!next->instant->flips.empty() &&
                         !std::all_of(plan.event_meta.begin(), plan.event_meta.end(), scheduled)))
        return;
    const auto is_late = [&](const HeldEventStop &st) {
        return std::find(late.begin(), late.end(), st.event_idx) != late.end();
    };
    sched.move(next->t, just_after(tout), is_late, /*switches=*/false);
}

bool Loop::timers_turn_here() {
    const Stop *next = sched.peek();
    if (!beside(next, integ.time()) || next->instant == nullptr || !next->instant->flips.empty())
        return false;
    const std::vector<HeldEventStop> &stops = next->instant->event_stops;
    return std::all_of(stops.begin(), stops.end(),
                       [&](const HeldEventStop &st) { return turns_at_the_row(st, integ.time()); });
}

bool Loop::beside(const Stop *next, double tout) const {
    return has_events && next != nullptr &&
           std::fabs(next->t - tout) <= kHeldTimerNearRow * std::max(std::fabs(tout), 1.0);
}

bool Loop::turns_at_the_row(const HeldEventStop &st, double tout) {
    return host.trigger_turns_on(st.event_idx, integ.time(), integ.state(), tout);
}

double Loop::next_event_time() const {
    return has_events ? std::min(host.next_pending_event_time(), as_written.read_again_at())
                      : never_again;
}

void Loop::apply(double t, const std::vector<RootHit> &hits, double root_tol) {
    // A scheduled stop on this very double is one batch with the roots found there (G7).
    std::optional<Stop> stop;
    if (sched.next_time() == t) {
        stop = sched.next();
        as_written.took(stop->instant.get());
        sched.advance();
        ++instants_;
    }
    if (!hits.empty())
        ++crossings_;
    apply_at(t, stop ? &*stop : nullptr, hits, root_tol);
}

void Loop::apply_at(double t, const Stop *stop, const std::vector<RootHit> &hits, double root_tol) {
    guard.stopped_at(t, hits);
    if (!host.one_instant(began_at, t))
        began_at = t;
    unless_closing_in(t, [&] {
        refuse_columns_off_corners(t);
        if (nc > 0)
            ColumnsBatch(*this, t, stop, hits, root_tol, sched.peek()).apply();
        else
            apply_plain(t, stop, hits, root_tol);
    });
}

template <class Work> void Loop::unless_closing_in(double t, Work work) {
    try {
        work();
    } catch (const StateAtRest &) {
        guard.refuse_if_closing_in(t);
        throw;
    } catch (const SensitivityRefusedForParameters &) {
        guard.refuse_if_closing_in(t);
        throw;
    }
}

} // namespace bngsim::held
