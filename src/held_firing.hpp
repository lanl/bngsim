// The events that fire at one instant of a held run (issue #2056): SBML L3's order of priorities,
// with its random draw among equals, delays, persistence, and events that arm each other.

#pragma once

#include "held_crossing_sides.hpp"
#include "held_engine.hpp"
#include "held_execution.hpp"
#include "held_pending_events.hpp"
#include "held_repeat_guard.hpp"
#include "held_resting_reads.hpp"
#include "held_size_jumps.hpp"
#include "held_strict_twins.hpp"
#include "held_triggers.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <random>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// What the events of a held run keep from one instant to the next.
struct EventRun {
    EventRun(CvodeUserData &data, const SolverSteps &steps, const HeldPlan &plan,
             std::uint64_t seed, double t_start, double t_end, const Tolerances &tol, bool columns)
        : model(data), solver(steps), tolerances(tol),
          triggers(model, plan, solver, t_start, columns), roots(plan, model.n_events),
          sides(model), unsettled(static_cast<std::size_t>(model.n_events), 1), jumps(model),
          repeats(model, solver, tol, t_start, t_end), with_columns(columns), draws(seed),
          draw_binding(model.model, draws), resting(model, solver, plan, tolerances, draws, t_end) {
        for (int ei = 0; ei < model.n_events; ++ei)
            for (const int sp : triggers.reads_of_its_own(ei))
                repeats.watch(sp);
    }
    EventRun(const EventRun &) = delete;
    EventRun &operator=(const EventRun &) = delete;

    EventModel model;
    SolverSteps solver;
    const Tolerances tolerances;
    Triggers triggers;
    EventRoots roots;
    CrossingSides sides;
    // By event: its trigger, or what an event has written of what it reads, has changed since the
    // run last went on, or it is the start.
    std::vector<char> unsettled;
    PendingEvents pending;
    SizeJumps jumps;
    RepeatGuard repeats;
    // The values the branch slots hold, for the record of each fire; null in a plain run.
    const std::vector<double> *branches = nullptr;
    std::vector<HeldFlip> bends; // Host::hold_bends
    const bool with_columns;
    // A draw in an event assignment takes its number from `draws`, as on run()'s loop (issue
    // #2351), for as long as this lives: the whole of a held run, plain or with columns. Declared
    // after it, so it is bound to a stream that exists and let go before the stream is.
    std::mt19937_64 draws;
    EventRngBinding draw_binding;
    RestingReads resting;
};

// What the run asks of its events at an instant (Host::fire_events).
struct EventInstant {
    double t;
    double *x;
    const std::vector<HeldEventStop> &stops;
    const std::vector<RootHit> &hits;
    const std::vector<int> &risers; // the events that turn true there, where the run knows them
    double root_tol;
    bool on_crossing;
    const std::function<void(int)> &on_after_fire;
    std::vector<int> &fired;
    std::vector<HeldEventFireInfo> *records; // null in a plain run
};

class Firing {
  public:
    Firing(EventRun &run, const EventInstant &at);

    // Fires them, and returns whether one wrote its values.
    bool fire();

  private:
    // ── Which turn true ─────────────────────────────────────────────────────
    void take_sides_of_the_hits();
    std::vector<int> read_triggers();
    bool read_at_its_stop(int ei, const HeldEventStop &stop);
    [[noreturn]] void refuse_an_equality_no_double_meets(int ei) const;
    bool read(int ei, bool held, bool hit);
    // Refuses the run where event `ei`, whose trigger held `was` and reads `now`, turns so by the
    // side of a surface that rounding has the state on (RestingReads).
    void refuse_a_turn_by_rounding(int ei, bool was, bool now);

    // ── The queue ───────────────────────────────────────────────────────────
    std::optional<std::size_t> last_record() const;
    Execution execution(int ei, std::optional<std::size_t> armed_by = {}, bool is_cascade = false);
    double delay_of(int ei, double d) const;
    void queue_the_risers(const std::vector<int> &risers);
    void queue_those_due();
    bool queue_the_strict_twins();
    void refuse_a_second_jump(int strict, int twin);
    void take_values_after_the_jumps();

    // ── One of them ─────────────────────────────────────────────────────────
    bool step();
    // Where the trigger of `one`, if it turned at this instant by itself, reads as it turned, or
    // empty for the state the run is in. `at (q >= c): S = piecewise(1, q >= c, 0)` sets 1
    // whichever side of `c` the rounding of the crossing has left q on. Where the trigger does not
    // read true, it is a little further along the flow, at the first place of those tried where it
    // does. A species an event has set at this instant stays there.
    std::vector<double> where_it_turned(const Execution &one);
    // The values `read` gives there, at `x`: one that is another there is taken. `read` is given
    // the state, and is called last with the one the values are of.
    std::vector<double>
    as_it_turned(const std::vector<double> &x,
                 const std::function<std::vector<double>(const double *)> &read);
    // Whether `one`, executed at `x`, where its trigger turned true, turns that false by what it
    // sets. Where that is a rounding off where the run is, the values it sets there are not the
    // ones it writes, which would leave `at (N > K): N = K` a rounding off K.
    bool turns_itself_off_at(std::vector<double> x, const Execution &one);
    double priority_of(const Execution &one);
    std::vector<std::size_t> next_in_order(bool a_jump_is_left);
    // The same where that side sets which of the `candidates` goes first, or what `one` assigns.
    void refuse_an_order_by_rounding(const std::vector<std::size_t> &candidates);
    void refuse_values_by_rounding(const Execution &one);
    std::size_t draw(std::vector<std::size_t> equals);
    bool lapsed(const Execution &one);
    void postpone(const Execution &one);
    std::vector<double> values_of(const Execution &one);
    void execute(const Execution &one);
    void note_writes(const Execution &one, const std::vector<double> &values);
    std::vector<double> branches_to_differentiate() const;
    void record(const Execution &one, const std::vector<double> &values, std::vector<double> x,
                std::vector<double> branches);

    // ── What it changes ─────────────────────────────────────────────────────
    void read_again_after(const Execution &one);
    bool reads_after(int ei, const Execution &one);
    void arm(int ei, bool awaits_jumps);
    void disarm(int ei);
    void settle_the_triggers();
    void note_those_that_turned_off();

    EventRun &run_;
    EventModel &m_;
    Triggers &triggers_;
    const EventInstant &at_;
    const double t_;
    double *const x_;
    std::vector<const HeldEventStop *> stop_of_; // by event; null for none
    std::vector<int> hit_of_;                    // by event: the direction of its hit, 0 for none
    EventResiduals residuals_;

    std::vector<bool> holds_; // the triggers, as the fires so far leave them
    std::vector<Execution> queue_;
    StrictTwins twins_;
    std::vector<char> written_;    // by species: a Triggers::Write
    std::vector<double> moved_by_; // by species: how far the largest single write moved it
    std::vector<int> turned_off_;  // the events that have turned their own trigger false
    double priority_ = 0.0;        // of the last one taken from the queue
    int taken_ = 0;
    bool wrote_ = false;
    bool writer_hair_past_ = false; // Execution::hair_past of the last one executed
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
