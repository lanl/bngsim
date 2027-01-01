// The loop of a held run: held::run's state, and its steps by name. What the run owes is said in
// held_engine.cpp, by the contract's numbers.

#pragma once

#include "bngsim/held.hpp"
#include "crossing_record.hpp"
#include "held_as_written.hpp"
#include "held_engine.hpp"
#include "held_first_flows.hpp"
#include "held_guard.hpp"
#include "held_order.hpp"
#include "held_schedule.hpp"
#include "held_settle.hpp"
#include "integrator.hpp"

#include <optional>
#include <set>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// What has changed so far at one instant.
struct Changes {
    std::vector<int> moved_events; // those that move the schedule
    bool rhs = false;              // a slot the right-hand side reads
    bool cells = false;            // a rooted slot
    bool has_lim = false;
    std::vector<double> lim; // the flows by their one-sided limit, where has_lim
    std::vector<SettledSurface> settled;
    Flips flips; // the slots set, in a run with columns
};

class Loop {
  public:
    Loop(Integrator &integ, Host &host, const HeldPlan &plan, const std::vector<double> &t_out,
         Ends *ends = nullptr, const std::vector<double> *before_jump = nullptr);

    RunEnd run();

    // The same run one step at a time and with no rows, for an integrator that takes single steps:
    // begin() once, and then step(), which goes to the integrator's next step or to the next place
    // something changes, at most to `tout`, and applies what does. Whether it has reached `tout`,
    // with all that changes there done.
    void begin() { start(); }
    bool step(double tout) { return go_on(tout); }
    // How many instants of the plan the run has taken, and at how many places it met a crossing.
    long instants() const { return instants_; }
    long crossings() const { return crossings_; }

  private:
    friend class ColumnsBatch;
    friend class EventJump;
    friend class TiedFires;

    // ── The start (src/held_start.cpp) ──────────────────────────────────────

    void start();
    // Puts each switch that starts on its surface on a side by G9 (D13, D16).
    void settle_at_start();
    // Fires the events at the start, in one batch (issue #2056).
    void fire_at_start();
    // Passes over the crossings of events' timers that the last run took on its last row, where the
    // plan has them again a rounding error after the start: too close for the solver to step to.
    void pass_timers_already_taken();
    // Jumps the columns that move a crossing the run begins on (start_jumps), once the first row is
    // taken: there the state is where it starts for every parameter value.
    void jump_at_start();
    // The columns `s` at `t` after the crossings the run or a replan starts on (start_jumps), which
    // it takes as past, and has left to come where a parameter moves them later. Of a replan's, a
    // crossing moves by what it does more than the events that set it: `fired` has the τ of each
    // that fired of its own. Refuses a column that moves an event's trigger off them. `before`: as
    // jump_again has it, of a run that goes on.
    std::vector<double> jump_late(double t, const std::vector<double> &s,
                                  const std::vector<std::vector<double>> &fired,
                                  const std::vector<double> *lim,
                                  const std::vector<SettledSurface> &surfaces,
                                  const std::vector<double> *before = nullptr);
    // The columns `s` of a run that goes on from one that jumped them at its end already, where
    // `flips` cross. Nothing has changed since: they stay as they are. A dose or a parameter has:
    // the crossing is in this run on one side of the parameter that moves it, and in the last on
    // the other, and the jump is that run's. `before` are the columns before the last run's.
    std::vector<double> jump_again(double t, const std::vector<double> &s,
                                   const std::vector<double> &before, const Flips &flips,
                                   const std::vector<double> &f_before,
                                   const std::vector<double> &f_after);
    // Keeps what the columns `before` were jumped from at `t`, where the run may end. `alone`: by
    // the plan's switches, with no event there and no crossing of the state.
    void note_jump(double t, bool alone, const std::vector<double> &before);
    // What the run leaves of that jump, where it ended on it.
    void say_last_jump(RunEnd &at) const;
    // The columns after the events `fires` at the start, their crossings not moving (tau = 0).
    std::vector<double> columns_after_start(const std::vector<HeldEventFireInfo> &fires,
                                            const std::vector<double> &s_before);
    // Restarts the integrator at the start, on the branches now set.
    void restart_at_start(const double *s);
    // Refuses the columns `s` that columns_off_surfaces finds.
    void refuse_columns_off_surfaces(double t, const std::vector<SettledSurface> &surfaces,
                                     const double *s);
    // Lists in `no_tau` the columns `s` that move the state off a jumping surface it is on at `t`
    // (g_p + g_x·s != 0), or that move ġ off 0 where the state is parked there (G9, D13). The
    // instant itself moves by `tau` in each column, over the flows `flows`, null where it does not
    // move. Those in `tied` are refused already.
    void columns_off_surfaces(double t, const std::vector<SettledSurface> &surfaces,
                              const double *s, const std::vector<double> *flows,
                              const std::vector<double> *tau, const std::vector<int> &tied,
                              std::vector<int> &no_tau);

    // ── From one row to the next (src/held_engine.cpp) ──────────────────────

    // To the row at `tout`: by scheduled stops alone, and by crossings, events and stops. Or to
    // where the run ends on the way there (ended_at).
    void go_by_stops(double tout);
    void go_by_crossings(double tout);
    // Goes to the next place something may change, at most to `tout`, and applies what does.
    // Whether the run is then done with everything up to the row at `tout`, or has ended.
    bool go_on(double tout);
    // Whether the run ends at `t`, before the row at `tout`: everything there is done. A row there
    // is asked itself.
    bool ends_at(double t, double tout);
    // Takes at the row at `tout`, where the run is, the crossing of an event's timer that the plan
    // has a little later, where the two are apart by the timer's rounding alone. In exact numbers
    // the timer is on its threshold there, and the row shows the event, as the previous engine has
    // it. On the last row the event would else be left to a run that goes on from this one, and be
    // lost where the timer is set again between the two. Whether there was one.
    bool take_timers_at_the_row(double tout);
    // The other way round: a trigger that turns just past its threshold (`T > 2`) and has its stop
    // on the row, or a little before, by the timer's rounding alone, turns after the row. Not where
    // the row before was one of these already: of two rows a double apart, the second is past it.
    void leave_timers_past_the_row(double tout);
    // Whether the next stop is a timer's crossing where the run is, but for the timer's rounding.
    bool timers_turn_here();
    bool beside(const Stop *next, double tout) const;
    bool turns_at_the_row(const HeldEventStop &st, double tout);
    // Applies all that changes at `t`: the scheduled stop there, the roots found there, and the
    // events due.
    void apply(double t, const std::vector<RootHit> &hits, double root_tol);
    void apply_at(double t, const Stop *stop, const std::vector<RootHit> &hits, double root_tol);
    // What `work` refuses the run for at `t` is refused as chattering instead where a switch's
    // crossings close in on it (contract D6).
    template <class Work> void unless_closing_in(double t, Work work);
    // Of the state the run comes to `t` with, before anything there changes it.
    void refuse_columns_off_corners(double t);
    // A delayed event's, or where the events are to be read once more.
    double next_event_time() const;

    // ── What an instant does (src/held_batch.cpp) ───────────────────────────

    // In a plain run. A run with columns has ColumnsBatch.
    void apply_plain(double t, const Stop *stop, const std::vector<RootHit> &hits, double root_tol);
    // Its scheduled flips; each surface's residual before them goes in `u_arrived`.
    void flip_plain(const Stop &stop, std::vector<double> &u_arrived, Changes &out);
    // Puts each switch on a surface, at one of `hits` or parked there, on a side by G9.
    void settle(double t, const std::vector<RootHit> &hits, const std::vector<double> *u_arrived,
                Changes &out);
    // Moves each of `clocks` to where the plan has it at an instant `t` (D7), where the run
    // integrated it within one instant of there: a rounding error to either side of a pulse's
    // edge, a power of the clock's distance from it is not finite, or is far from its value there.
    // Not one that would go over a surface there, or onto it: the run finds that crossing itself,
    // which is not the switches' of this instant. Whether it moved one.
    bool land_clocks(const HeldClocks &clocks, double t);

    // The end of a plan worked out again at `t`, for which there is no more to plan on the last
    // row.
    double plan_end(double t) const { return t < t_last ? t_plan : t_last; }
    // Reads the switches again after event `fired` at `t`.
    void after_fire(double t, int fired, Changes &out);
    void read_moved_switches(double t, int fired, Changes &out); // those the plan schedules
    // Sets the slots a replan at `t` moved: false where it moved none.
    bool flip_replanned(double t, const HeldRescheduleResult &rr);
    // Plans the stops after `t` again, where events moved them; `s` are the columns after the
    // events, null in a plain run. Whether it moved a slot.
    bool replan_after(double t, const std::vector<int> &moved_events, const double *s);
    // Has `to` take the stops of the triggers those events moved from the run itself, where it can
    // place them all (HeldTimer, #2477).
    bool place_timers(double t, const std::vector<int> &moved_events, StopSchedule &to);
    // Reads the right-hand side on the branches just set into `f`, the columns' with it where the
    // integrator gives theirs, and checks it before the integrator is handed them (D8); `lim`, the
    // flows by their one-sided limit, in place of the right-hand side. Where the flows have no
    // value there it puts in `first_steps` how the run begins (read_first_flows). Whether the
    // integrator, once it has restarted, is to be given what this found (give_first_flows).
    // `bend`: as in columns_opening.
    bool check_flows(double t, const double *s, const std::vector<double> *lim = nullptr,
                     bool bend = false);
    void give_first_flows(double t);
    // Puts in `flows`, read at `t` where the state is, the limit just after of each entry that has
    // no value there or, by `lim`, another than the flows next to it. With `to_start`, one that
    // grows with a finite integral is 0. `of_s`, where given, are the columns', read at `s`.
    std::vector<FirstStep> take_limits(double t, const std::vector<double> *lim, bool to_start,
                                       std::vector<double> &flows, const double *s = nullptr,
                                       std::vector<double> *of_s = nullptr);

    Integrator &integ;
    Host &host;
    const HeldPlan &plan;
    const std::vector<double> &t_out;
    const double t0;
    const double t_last;
    const double t_plan; // HeldPlan::t_end, and no less than t_last
    const double t_span;
    const int n;
    const int nc;
    const bool has_roots;
    const bool has_events;
    Ends *const ends;
    std::optional<double> ended_at; // where the run ended short of a row
    StopSchedule sched;
    bool may_place_timers = false; // HeldRescheduleResult::may_place_timers of the last replan
    std::set<int> placed_since;    // the events place_timers() has served since
    AsWritten as_written;
    CrossingGuard guard;
    long instants_ = 0;
    long crossings_ = 0;
    std::vector<double> f;
    std::vector<double> fs;
    std::vector<FirstStep> first_steps;
    double began_at; // where the instant the run is at began: its batches can be a rounding apart
    std::vector<double> start_lim; // the flows at the start by their one-sided limit
    bool has_start_lim = false;
    std::vector<SettledSurface> start_surfaces; // those the state starts on
    // The crossings that the run, or since then a replan, starts on, until the columns have jumped
    // there (HeldPlan::start_jumps and start_triggers).
    std::vector<HeldFlip> start_jumps;
    std::vector<std::vector<double>> start_triggers;
    const std::vector<double> *before_last_jump; // held::run's `before_jump`
    struct LastJump {
        double t = std::numeric_limits<double>::quiet_NaN();
        bool alone = false;
        std::vector<double> before;
    } last_jump;
    double t_prev_row;
    double t_arrived; // the last time refuse_columns_off_corners() was asked at, or the start
    // In a run with columns, for the order checks on an instant close after (D15), the latest last:
    // the scheduled instants that flipped a slot the right-hand side reads, the crossings, and the
    // instants events fired at.
    std::vector<RecentFlips> recent_sched;
    std::vector<RecentFlips> recent_roots;
    std::vector<RecentEvents> recent_events;
    // The last scheduled instant that flipped any slot, for a strict event fired a double after it
    // (#2376).
    std::optional<RecentFlips> last_flips;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
