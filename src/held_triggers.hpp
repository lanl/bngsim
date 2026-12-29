// The triggers of a held run's events (issue #2056): what each one holds, and how it is read.

#pragma once

#include "bngsim/held.hpp"
#include "cvode_impl.hpp"
#include "held_roots.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// The model, as the events of a held run read it.
struct EventModel {
    explicit EventModel(CvodeUserData &d)
        : data(d), model(*d.model), events(model.events()), eval(model.evaluator()),
          ns(model.n_species()), n_events(model.n_events()) {}

    CvodeUserData &data;
    NetworkModel &model;
    const std::vector<Event> &events;
    ExpressionEvaluator &eval;
    const int ns;
    const int n_events;
    const HeldRootRuntime *roots = nullptr; // null in a run with none
    const Event &event(int ei) const { return events[static_cast<std::size_t>(ei)]; }
    // Whether event `ei` is a jump of a compartment's size.
    bool resizes(int ei) const { return !event(ei).size_jump_compartment.empty(); }
    // Event `ei` as a message names it.
    std::string name(int ei) const {
        return event(ei).id.empty() ? std::to_string(ei) : event(ei).id;
    }

    // Puts the model at (t, x).
    void at(double t, const double *x) { sync_model(model, t, x, ns); }
    // Event `ei`'s trigger where the model is, and its residual, 0 where it has none. On the
    // surface of what the trigger compares the state with, that has the side the run knows it has.
    bool trigger(int ei) {
        const int beside = roots != nullptr ? roots->trigger_beside_a_surface(ei) : -1;
        return eval.evaluate(beside >= 0 ? beside : event(ei).trigger_expr_idx) > 0.5;
    }
    bool trigger_as_written(int ei) { return eval.evaluate(event(ei).trigger_expr_idx) > 0.5; }
    double residual(int ei) {
        const int gidx = model.event_trigger_residual_expr(ei);
        return gidx >= 0 ? eval.evaluate(gidx) : 0.0;
    }
    // The flows at (t, x). The model is no longer at (t, x) after it.
    std::vector<double> flows(double t, const double *x) {
        std::vector<double> f(static_cast<std::size_t>(ns), 0.0);
        derivs_as_stepped(data, t, x, f.data());
        return f;
    }
};

// The tolerances of a run. `each_atol` is by species, empty where one serves for all.
struct Tolerances {
    double rtol = 0.0;
    double atol = 0.0;
    const std::vector<double> &each_atol;

    double atol_of(std::size_t species) const {
        return each_atol.empty() ? atol : each_atol[species];
    }
};

// CVODES, as the events of a held run ask it.
struct SolverSteps {
    void *cvode_mem = nullptr;
    SUNContext ctx = nullptr;
    // The steps before CVODES' own count: those of its earlier starts in this run, and those of
    // the runs this one goes on from.
    const long int *closed = nullptr;
    long int before = 0;

    // The steps taken since the chain of runs this one goes on from began.
    long int taken() const {
        long int open_steps = 0;
        if (cvode_mem != nullptr)
            CVodeGetNumSteps(cvode_mem, &open_steps);
        return before + *closed + open_steps;
    }
    double last_step() const {
        sunrealtype h = 0.0;
        if (cvode_mem != nullptr)
            CVodeGetLastStep(cvode_mem, &h);
        return static_cast<double>(h);
    }
    double current_time() const {
        sunrealtype t = 0.0;
        if (cvode_mem != nullptr)
            CVodeGetCurrentTime(cvode_mem, &t);
        return static_cast<double>(t);
    }
};

// The shortest time before `t` at which a trigger is read to see on which side it was: past the
// rounding of `t`, of CVODES' last step, and of one instant.
inline double smallest_probe(double t, double last_step) {
    const double eps = std::numeric_limits<double>::epsilon();
    return 2.0 * std::max(100.0 * eps * (std::fabs(t) + std::fabs(last_step)),
                          kSwitchInstantUlps * eps * std::max(std::fabs(t), 1.0));
}

// What the trigger of each event of a run holds.
class Triggers {
  public:
    Triggers(EventModel &model, const HeldPlan &plan, const SolverSteps &solver, double t_start,
             bool with_columns);

    // Gives the run's roots what they read of the triggers.
    void attach(HeldRootRuntime *roots);

    bool holds(int ei) const { return holds_[static_cast<std::size_t>(ei)]; }
    const std::vector<bool> &held() const { return holds_; }

    // Whether the plan lists every crossing of trigger `ei`.
    bool scheduled(int ei) const { return is_scheduled_[static_cast<std::size_t>(ei)]; }
    bool moves_schedule(int ei) const {
        return ei >= 0 && ei < m_.n_events && moves_schedule_[static_cast<std::size_t>(ei)];
    }
    // Whether event `fired` moves a scheduled crossing of event `ei`'s trigger: a clock it reads,
    // the rate that clock counts at, or the threshold.
    bool moves_trigger(int fired, int ei) const {
        if (!moves_schedule(fired))
            return false;
        const auto &moved = plan_.event_meta[static_cast<std::size_t>(fired)].moved_triggers;
        return std::binary_search(moved.begin(), moved.end(), ei);
    }
    // Whether event `ei`, which moves the schedule, assigns species `sp` what it holds, or can.
    bool gives_back(int ei, int sp) const {
        if (!moves_schedule(ei))
            return false;
        const auto &own = plan_.event_meta[static_cast<std::size_t>(ei)].gives_back;
        return std::find(own.begin(), own.end(), sp) != own.end();
    }
    // Whether trigger `ei` holds on the threshold of each clock it reads: `S >= 2`, not `S > 2`.
    bool holds_on_threshold(int ei) const {
        return plan_.event_meta[static_cast<std::size_t>(ei)].holds_on_threshold == true;
    }
    // Every species trigger `ei` reads, through a held switch too.
    const std::vector<int> &reads(int ei) const { return reads_[static_cast<std::size_t>(ei)]; }
    // Those that its own event sets.
    std::vector<int> reads_of_its_own(int ei) const {
        std::vector<int> own;
        for (const auto &assigned : m_.event(ei).assignments)
            if (std::find(reads(ei).begin(), reads(ei).end(), assigned.first) != reads(ei).end())
                own.push_back(assigned.first);
        return own;
    }
    // What the events of an instant have done to a species: nothing, set it, or, after a delay,
    // given it back what it held as their strict trigger turned true (`S = S`).
    enum Write : char { UNTOUCHED, SET, GIVEN_BACK };
    // Whether it reads a species that `written` has as set or given back (Write).
    bool reads_any(int ei, const std::vector<char> &written) const {
        return std::any_of(reads(ei).begin(), reads(ei).end(), [&](int sp) {
            return sp >= 0 && sp < m_.ns && written[static_cast<std::size_t>(sp)] != UNTOUCHED;
        });
    }

    // ── The start (src/held_event_start.cpp) ────────────────────────────────

    // What the run this one goes on from left: rates_at_crossing(), and the state.
    void carry_on(const std::vector<std::vector<double>> &rates_at_crossing,
                  const std::vector<double> &state);
    // Reads the triggers at (t0, x), and returns those that turn true there. `carry`: what the
    // run this one goes on from left, null where there is none.
    std::vector<int> start(double t0, const double *x, const NetworkModel::EventCarry *carry);
    // Reads them again, after events at the start.
    void read_after_start(double t0, const double *x);
    // Issues #340, #934: triggers that start exactly on their threshold.
    void hold_those_on_a_threshold(double t0, const double *x);

    // ── On the way ──────────────────────────────────────────────────────────

    // Ends the touches the run has left at `t`. A trigger is true only on one (`time == 2 ||
    // time == 3`), and falls even where `t` is on the next. Whether one fell whose delayed
    // executions do not outlive it.
    bool leave_touches(double t);
    // Host::read_triggers and Host::hold_triggers.
    std::vector<char> read_those_of_the_state(double t, const double *x);
    void keep_on_sides(std::vector<signed char> sides) { sides_ = std::move(sides); }

    // ── At an instant ───────────────────────────────────────────────────────

    // Whether trigger `ei` was read at a later time than `t`, or fell or rose at one.
    bool read_later_than(int ei, double t) const {
        return t < changed_at_[static_cast<std::size_t>(ei)];
    }
    // Takes `now` for what trigger `ei` holds from `t` on.
    void set(int ei, bool now, double t) {
        const auto ui = static_cast<std::size_t>(ei);
        if (holds_[ui] != now)
            changed_at_[ui] = t;
        holds_[ui] = now;
    }
    // The same after a batch of events, which a trigger may have fallen on.
    void set_after_batch(int ei, bool now, double t) {
        const auto ui = static_cast<std::size_t>(ei);
        if (holds_[ui] && !now)
            fell_in_batch_at_[ui] = t;
        set(ei, now, t);
    }
    // An equality passed through cleanly is false again at once.
    void leave_equality(int ei) { holds_[static_cast<std::size_t>(ei)] = false; }
    // A trigger that fell on what a batch wrote and rises again within one instant of it fell by
    // its clock's rounding alone: an event that set its clock to its value at the trigger (`at 2
    // after (S >= 1.5), fromTrigger=true: S = S`, SBML 01798) set it to the threshold, where the
    // trigger holds, a rounding error short of it. It holds still and does not fire again.
    //
    // Not so one that does not hold on its threshold (`S > 0`), which an event set S to: that
    // write turned it false, and its event fires again (read_after_write).
    void rise_in_the_instant(int ei, double t);

    // On a touch at `t`, or `now` where the trigger is not on one still.
    bool on_the_same_touch(int ei, double t) const {
        const auto ui = static_cast<std::size_t>(ei);
        return on_touch_[ui] != 0 && one_switch_instant(t, touch_t_[ui]);
    }
    void take_touch(int ei, double t) {
        on_touch_[static_cast<std::size_t>(ei)] = 1;
        touch_t_[static_cast<std::size_t>(ei)] = t;
    }

    // Trigger `ei` where the model is, at `t`: false while the start holds it.
    bool read(int ei, double t) { return !held_by_the_start(ei, t) && m_.trigger(ei); }
    // The same a double past `t`. Leaves the model at (t, x).
    bool read_just_past(int ei, double t, const double *x);
    // A trigger the schedule places (contract D7) read off the integrated state at a continued
    // leg's start, after a batch wrote what it reads, and where a delayed, non-persistent
    // execution is applied (issue #2383). It takes the value read, as any trigger does, unless
    // that value is the one before a crossing the schedule has taken: its clocks stand short of
    // the threshold by no more than the rounding of the steps taken (`clock_reach`). Read as it
    // stands, it would fall there, and rise again where a replan from the integrated clock has it
    // cross a little later, and fire twice. A clock past a crossing still to come reads the value
    // after it, and the trigger takes it there, as it did before. A batch that sets a clock that
    // close short of a threshold it has crossed sets it at the threshold, as the run loop takes it
    // where such a trigger rises again within one instant (SBML 01798): the trigger holds there,
    // and a delayed execution it armed is kept. A clock set further off is read as set.
    bool read_scheduled(int ei, double t, const double *x, bool held) {
        const bool raw = read(ei, t);
        return raw == held || !short_of_taken_crossing(ei, t, x, held) ? raw : held;
    }
    // Host::trigger_turns_on: whether trigger `ei` reads what it holds a rounding of its clocks
    // before the time `row`, and the other a rounding after it.
    bool turns_on(int ei, double t, const double *x, double row);
    // Before event `fired` writes at `t`: notes which of the triggers it moves read otherwise than
    // they hold (`holds`).
    void note_those_off_their_value(int fired, double t, const std::vector<bool> &holds);
    // The same after an event has written at `t` what moves the trigger, and the events of its
    // batch have done `written` to the species. A clock none of them wrote keeps the crossing it
    // has just taken. One they set onto the threshold stands on it for that instant, whichever way
    // it runs from there: a countdown set back to its full time turns `T >= full` true, and `T >
    // full` false. One given back the value it had as a strict trigger turned true is a hair past
    // that one's threshold, and the trigger holds what it held. And an event that fires as its
    // trigger turns true (`itself`), and sets the clock back onto the threshold, fires once: `at (T
    // > 2): T = 2` would fire without end. Where it stops the clock there too, the trigger is
    // false, and turns true where another event starts the clock again. `moved_by`: how far the
    // largest single write moved each species. A clock set to where it stood but for its rounding
    // is one no event wrote: `at (time >= 12): T = 1.2` where T comes to 1.2 at 12 by itself.
    bool read_after_write(int ei, double t, const double *x, bool held,
                          const std::vector<char> &written, const std::vector<double> &moved_by,
                          bool itself);
    // Whether the last read_after_write of trigger `ei`, of what its own event wrote as it turned
    // true, found a clock of it back on the threshold: it held, and would fire without end.
    bool put_back_by_itself(int ei) const { return put_back_[static_cast<std::size_t>(ei)] != 0; }
    // What a trigger that reads the state, and holds `held`, holds now that it reads `raw`: `held`
    // where keep_on_sides keeps it on that side.
    bool kept(int ei, bool raw, bool held) const {
        return !sides_.empty() && sides_[static_cast<std::size_t>(ei)] == int{held} ? held : raw;
    }

    // Whether trigger `ei` reads a species some reaction changes.
    bool reads_a_moving_species(int ei) const {
        return reads_a_moving_species_[static_cast<std::size_t>(ei)] != 0;
    }
    // How far, in time, a clock at `xc` moving at `rate` can stand from where the schedule has it.
    double clock_reach(double xc, double rate, double t) const;
    // Notes the clocks' rates, of the flows `f`, where the schedule takes a crossing of trigger
    // `ei`, for a clock an event stops before the trigger is read again.
    void note_rates_at_crossing(int ei, const std::vector<double> &f);
    const std::vector<std::vector<double>> &rates_at_crossing() const { return rate_at_crossing_; }

    // ── Triggers that start on their threshold ──────────────────────────────

    bool held_by_the_start(int ei, double t) const {
        return start_hold_[static_cast<std::size_t>(ei)] != 0 && t < start_hold_end_;
    }
    // Before an event writes at `t`: notes the residual of each that the start holds.
    void note_those_held(double t);
    // After it: lets go of trigger `ei` where the event moved its residual.
    void let_go_if_moved(int ei, double t);
    // Refuses the columns where event `ei` fires at `t` still at the start, having left its
    // threshold with no first-order motion.
    void refuse_flat_start(int ei, double t) const;

  private:
    // Trigger `ei` where a leg starts that goes on from another, which left it `held`. One the
    // schedule places keeps that value where its clocks stand a rounding short of the crossing the
    // last leg took (issue #2383), and is read as after an event's write where one was set since.
    bool read_at_leg_start(int ei, double t0, const double *x, bool held);
    // Notes what was set since the last leg, which left the triggers `held`.
    void note_what_was_set(double t0, const double *x, const std::vector<char> &held);
    // Whether the schedule has trigger `ei` turn a rounding error past the start `t0`. It is read
    // there, and stands at `t0` as the last leg left it: that leg took the crossing it ended on,
    // which this one's rounding places a little later, or ended a rounding error before it.
    bool turns_at_once(int ei, double t0) const;
    void read_supports();
    std::vector<double> rates_now(int ei, double t, const double *x);
    std::vector<double> clock_rates(int ei, double t, const double *x);
    double least_reach(int ei, double t, const double *x, const std::vector<double> &rates) const;
    bool read_with_clocks_moved(int ei, double t, const double *x, const std::vector<double> &rates,
                                double dt);
    // Whether trigger `ei`, put back onto its threshold at (t, x), holds `held` again a rounding
    // later, as its clocks run now.
    bool turns_back_at_once(int ei, double t, const double *x, bool held);
    // Whether what trigger `ei` reads after a write is not what it holds only by the rounding of
    // the clocks that the write left where they were (read_after_write).
    bool as_it_was(int ei, double t, const double *x, bool held, std::vector<char> written,
                   const std::vector<double> &moved_by);
    // Whether trigger `ei` stands as `held` on by the rounding of the clocks it reads, those not
    // in `set` where that is given.
    bool short_of_taken_crossing(int ei, double t, const double *x, bool held,
                                 const std::vector<char> *set = nullptr);

    EventModel &m_;
    const HeldPlan &plan_;
    const SolverSteps &solver_;
    const double t_start_;
    const bool with_columns_;

    std::vector<bool> holds_;
    std::vector<double> changed_at_; // when each last rose or fell
    // Where each last fell on what a batch of events wrote, or at a leg's start from where the
    // last leg left it, not on a crossing of its own (-inf where it has not).
    std::vector<double> fell_in_batch_at_;
    std::vector<double> set_false_at_; // where a write last turned each false, or -inf
    std::vector<char> off_before_;     // note_those_off_their_value
    std::vector<char> put_back_;       // put_back_by_itself
    std::vector<double> left_at_;      // the state the last leg left; empty where it is not known
    std::vector<char> set_since_;      // by species: a Write
    std::vector<double> moved_since_;  // by species: how far it was moved since that leg
    std::vector<bool> moves_schedule_;
    std::vector<bool> is_scheduled_;

    // Those that start on their threshold, held false until start_hold_end_; of those, the ones
    // that leave it with no first-order motion; and the residual of each before an event writes.
    std::vector<char> start_hold_;
    std::vector<char> flat_start_;
    std::vector<double> residual_before_;
    double start_hold_end_ = 0.0;

    std::vector<char> on_touch_; // whether each is on a scheduled touch, and its time
    std::vector<double> touch_t_;
    std::vector<signed char> sides_; // Host::hold_triggers

    std::vector<std::vector<int>> support_; // the species each reads
    std::vector<std::vector<int>> reads_;   // and those it reads through a held switch too
    // Per event, the rates of the clocks it reads (support_'s order) where the schedule last took
    // its trigger's crossing; empty until it has (issue #2383).
    std::vector<std::vector<double>> rate_at_crossing_;
    std::vector<char> reads_a_moving_species_;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
