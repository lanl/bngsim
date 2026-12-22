// The loop of a held run: held::run's state, and its steps by name. What the run owes is said in
// held_engine.cpp, by the contract's numbers.

#pragma once

#include "bngsim/held.hpp"
#include "crossing_record.hpp"
#include "held_as_written.hpp"
#include "held_column_jump.hpp"
#include "held_engine.hpp"
#include "held_schedule.hpp"
#include "held_settle.hpp"
#include "integrator.hpp"

#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// The last instant an event fired at, for the D15 checks on an instant close after it.
struct RecentEventBatch {
    bool valid = false;
    double t = 0.0;
    double band = 0.0;
    std::vector<double> x_before;
    std::vector<double> x_after;
    std::vector<double> tau; // length nc
    std::vector<crossing::Fire> fires;
};

// What the events fired at one instant have changed so far (G7 step 4).
struct AfterFires {
    std::vector<int> moved_events; // those that move the schedule
    bool rhs = false;              // a slot the right-hand side reads
    bool cells = false;            // a rooted slot
    bool has_lim = false;
    std::vector<double> lim; // the flows by their one-sided limit, where has_lim
    std::vector<SettledSurface> settled;
};

class Loop {
  public:
    Loop(Integrator &integ, Host &host, const HeldPlan &plan, const std::vector<double> &t_out);

    void run();

  private:
    // ── The start (src/held_start.cpp) ──────────────────────────────────────

    void start();
    // Puts each switch that starts on its surface on a side by G9 (D13, D16).
    void settle_at_start();
    // Fires the events at the start, in one batch (issue #2056).
    void fire_at_start();
    // The columns after the events `fires` at the start, their crossings not moving (tau = 0).
    std::vector<double> columns_after_start(const std::vector<HeldEventFireInfo> &fires,
                                            const std::vector<double> &s_before);
    // Restarts the integrator at the start, on the branches now set.
    void restart_at_start(const double *s);
    // Refuses the columns `s` that move the state off a jumping surface it is on at `t` (g_p +
    // g_x·s != 0), or that move ġ off 0 where the state is parked there (G9, D13).
    void refuse_columns_off_surfaces(double t, const std::vector<SettledSurface> &surfaces,
                                     const double *s);

    // ── From one row to the next (src/held_engine.cpp) ──────────────────────

    // To the row at `tout`: by scheduled stops alone, and by crossings, events and stops.
    void go_by_stops(double tout);
    void go_by_crossings(double tout);
    // Goes to the next place something may change, at most to `tout`, and applies what does.
    // Whether the run is then done with everything up to the row at `tout`.
    bool go_on(double tout);
    // Applies all that changes at `t`: the scheduled stop there, the roots found there, and the
    // events due.
    void apply(double t, const std::vector<RootHit> &hits, double root_tol);
    double next_pending_event() const;

    // ── What an instant does (src/held_batch.cpp) ───────────────────────────

    // A scheduled stop, of a run with no events; and roots found with no stop there, of one with
    // no events and no columns.
    void apply_stop(const Stop &s, const std::vector<RootHit> &extra_hits);
    void apply_roots(double t_root, const std::vector<RootHit> &hits);
    // Any instant of a run with events, plain and with columns.
    void apply_plain_event_batch(double t_evt, const Stop *sched_stop,
                                 const std::vector<RootHit> &all_hits, double root_tol);
    void apply_event_columns_batch(double t_evt, const Stop *sched_stop,
                                   const std::vector<RootHit> &all_hits, double root_tol,
                                   const Stop *next_sched_stop);
    // Any instant of a run with roots and columns, and no events.
    void apply_rooted_columns_batch(double t_evt, const Stop *sched_stop,
                                    const std::vector<RootHit> &hits, double root_tol,
                                    const Stop *next_sched_stop);

    // Reads the switches again after event `fired` at `t`.
    void after_fire(double t, int fired, AfterFires &out);
    // Sets the slots a replan at `t` moved: false where it moved none.
    bool flip_replanned(double t, const HeldRescheduleResult &rr);
    // Plans the stops after `t` again, where events moved them; `s` are the columns after the
    // events, null in a plain run. Whether it moved a slot.
    bool replan_after(double t, const std::vector<int> &moved_events, const double *s);
    // Checks the right-hand side on the branches just set, the columns' with it where the
    // integrator gives theirs, before the integrator is handed them (D8); `lim`, the flows by
    // their one-sided limit, in place of the right-hand side.
    void check_flows(double t, const double *s, const std::vector<double> *lim = nullptr);

    Integrator &integ;
    Host &host;
    const HeldPlan &plan;
    const std::vector<double> &t_out;
    const double t0;
    const double t_last;
    const double t_span;
    const int n;
    const int nc;
    const bool has_roots;
    const bool has_events;
    StopSchedule sched;
    AsWritten as_written;
    std::vector<double> f;
    std::vector<double> fs;
    std::vector<double> start_lim; // the flows at the start by their one-sided limit
    bool has_start_lim = false;
    double t_prev_row;
    RecentBatch last_sched;
    // All scheduled flips at the last scheduled stop (including non-RHS flips),
    // checked against a strict event fire moved 1 ulp past that crossing (#2376).
    RecentBatch last_sched_any;
    RecentBatch last_root;
    RecentEventBatch last_event;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
