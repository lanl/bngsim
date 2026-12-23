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
//   where no branch flips, as today's engine does (#1286).
// * G6, D1: a row asked at t reports the solution at t, and a row exactly on
//   an instant the state and columns after it (D1 (a)): the instants at or
//   before a row are applied before the row is recorded. It reads a switch
//   that crosses there as its condition gives it at that instant, which can be
//   the side before (HeldInstant::row_flips, D1 as revised for #2056).
// * G7: the flips of one instant are one batch.
// * G9, D13, D16: a state on its surface (at the start, at a located crossing,
//   or parked when another switch flips) is classified by G9's rule using
//   crossing::side_on_surface (with flow term scales for balanced one-species
//   flows). Coupled switches located together are classified jointly; more than
//   one valid solution without the written branch holding is refused by name
//   (solver.branch_not_unique, D16). A slide is refused by name until #2057.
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

#include "held_loop.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

namespace bngsim::held {

void run(Integrator &integ, Host &host, const HeldPlan &plan, const std::vector<double> &t_out) {
    if (!t_out.empty())
        Loop(integ, host, plan, t_out).run();
}

Loop::Loop(Integrator &integ, Host &host, const HeldPlan &plan, const std::vector<double> &t_out)
    : integ(integ), host(host), plan(plan), t_out(t_out), t0(t_out.front()), t_last(t_out.back()),
      t_span((t_last > t0) ? (t_last - t0) : 1.0), n(integ.size()), nc(integ.columns()),
      has_roots(host.n_roots() > 0), has_events(host.n_events() > 0), sched(plan, t0),
      as_written(integ, host, plan, sched, t0), f(static_cast<std::size_t>(n)),
      fs(static_cast<std::size_t>(n) * static_cast<std::size_t>(nc)), t_prev_row(t0) {}

void Loop::run() {
    start();
    as_written.row(0, t0);
    for (std::size_t i = 1; i < t_out.size(); ++i) {
        host.tick();
        const double tout = t_out[i];
        if (has_roots || has_events)
            go_by_crossings(tout);
        else
            go_by_stops(tout);
        as_written.row(static_cast<int>(i), tout);
    }
}

void Loop::go_by_stops(double tout) {
    for (; sched.has_next() && sched.peek()->t <= tout; sched.advance()) {
        host.tick();
        const Stop &s = *sched.peek();
        as_written.took(s.instant);
        if (integ.too_close(s.t))
            host.in_band(integ.time(), s.t, integ.state());
        else
            integ.advance(s.t, s.t);
        apply_stop(s, {});
    }
    if (tout == integ.time())
        return;
    if (integ.too_close(tout))
        host.in_band(integ.time(), tout, integ.state());
    else
        integ.advance(tout, sched.next_time());
}

void Loop::go_by_crossings(double tout) {
    while (!go_on(tout)) {
    }
    if (has_events)
        host.on_event_advance(t_prev_row, tout, integ.state(), /*at_output=*/true);
    host.check_rest(tout, t_prev_row, t_last, integ.state(), false);
    t_prev_row = tout;
}

bool Loop::go_on(double tout) {
    host.tick();
    const double pending = next_pending_event();
    const double next_stop = std::min(sched.next_time(), pending);
    const double target = std::min(tout, next_stop);
    AdvanceResult found;
    if (integ.time() == target) {
        // Already there.
    } else if (integ.too_close(target)) {
        // What is read again just past an instant is read at the state there.
        if (target == tout || target != just_after(integ.time()))
            host.in_band(integ.time(), target, integ.state());
    } else {
        const double from = integ.time();
        found = integ.advance(tout, next_stop);
        if (has_events)
            host.on_event_advance(from, integ.time(), integ.state(), /*at_output=*/false);
    }
    const bool at_root = found.outcome == AdvanceOutcome::Root;
    const double t = at_root ? integ.time() : target;
    if (!at_root && sched.next_time() != t && !(pending <= t))
        return true; // the row, with nothing else at it
    if (at_root)
        apply(t, found.hits, found.root_tol);
    else
        apply(t, {}, 0.0);
    return t == tout && sched.next_time() > tout && next_pending_event() > tout;
}

double Loop::next_pending_event() const {
    return has_events ? std::min(host.next_pending_event_time(), as_written.read_again_at())
                      : never_again;
}

void Loop::apply(double t, const std::vector<RootHit> &hits, double root_tol) {
    // A scheduled stop on this very double is one batch with the roots found there (G7). An event
    // may replace the stops after it, and its instant with them, so its instant is copied.
    std::optional<Stop> stop;
    HeldInstant instant;
    if (sched.next_time() == t) {
        stop = *sched.peek();
        as_written.took(stop->instant);
        if (has_events && stop->instant != nullptr) {
            instant = *stop->instant;
            stop->instant = &instant;
        }
        sched.advance();
    }
    const Stop *at = stop ? &*stop : nullptr;
    if (has_events && nc > 0)
        apply_event_columns_batch(t, at, hits, root_tol, sched.peek());
    else if (has_events)
        apply_plain_event_batch(t, at, hits, root_tol);
    else if (has_roots && nc > 0)
        apply_rooted_columns_batch(t, at, hits, root_tol, sched.peek());
    else if (at != nullptr)
        apply_stop(*at, hits);
    else
        apply_roots(t, hits);
}

} // namespace bngsim::held
