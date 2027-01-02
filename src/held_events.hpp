// The held engine's event runtime (issue #2056).

#pragma once

#include "cvode_impl.hpp"
#include "held_engine.hpp"
#include "held_firing.hpp"
#include "held_roots.hpp"

#include <functional>
#include <utility>
#include <vector>

namespace bngsim {

// The events of a held run (issue #2056), with SBML L3's meaning: priorities, a seeded draw among
// equals, values from the trigger time, delays, persistence and compartments' size jumps, and what
// a run leaves for one that goes on from it. Its parts are in bngsim::held: the triggers
// (held_triggers.hpp), what waits out a delay (held_pending_events.hpp), and the events of one
// instant (held_firing.hpp).
class CvodeSimulator::Impl::HeldEventRuntime {
  public:
    HeldEventRuntime(Impl &impl, const HeldSolver &solver, const HeldPlan &plan,
                     const SolverOptions &opts, double t_start, double t_end, bool with_columns);

    void attach_roots(HeldRootRuntime *roots);
    // The values the branch slots hold, which a run with columns records at each fire.
    void attach_branches(const std::vector<double> *b) { run_.branches = b; }

    int n_events() const { return run_.model.n_events; }
    bool moves_schedule(int ei) const { return run_.triggers.moves_schedule(ei); }
    double earliest_pending() const { return run_.pending.earliest(); }
    // Host::go_on_from.
    void go_on_from(double t, const double *x);

    // Reads the triggers at the start (t0, x), and puts those that turn true in `t0_firing`.
    // Whether events fire there, one that waited over from the last run among them.
    bool init_at_start(double t0, const double *x, std::vector<int> &t0_firing);
    // After the events at the start, if any `t0_fired`.
    void finish_at_start(double t0, const double *x, bool t0_fired);
    // The run has come to (t_now, x).
    void on_advance(double t_now, const double *x, bool at_output);
    // Whether events read switches that the state can come to rest on, and the run is to look at
    // that at the end of each step; and it has taken one to (t, x). A solve for a steady state
    // does not (Host::take_rest).
    bool looks() const { return run_.resting.any(); }
    void look(double t, const double *x);
    void take_rest() { run_.resting.stand_down(); }
    // Whether an event can turn its own trigger false; and, of those that have, once the run has
    // come to (t_now, x) and fired every event up to there.
    bool watches() const { return run_.repeats.watches(); }
    void refuse_one_left_behind(double t_now, const double *x) {
        run_.repeats.refuse_one_left_behind(t_now, x, run_.draws);
    }

    // Host::trigger_turns_on.
    bool turns_on(int ei, double t, const double *x, double row) {
        return run_.triggers.turns_on(ei, t, x, row);
    }
    // Host::read_triggers, Host::triggers_held, Host::hold_triggers, Host::hold_bends and
    // Host::fire_events.
    std::vector<char> read_triggers(double t, const double *x) {
        return run_.triggers.read_those_of_the_state(t, x);
    }
    std::vector<char> triggers_held() const {
        return {run_.triggers.held().begin(), run_.triggers.held().end()};
    }
    void hold_triggers(std::vector<signed char> sides) {
        run_.triggers.keep_on_sides(std::move(sides));
    }
    void hold_bends(std::vector<HeldFlip> bends) { run_.bends = std::move(bends); }
    bool fire_events(double t_now, double *x, const std::vector<HeldEventStop> &scheduled_stops,
                     const std::vector<RootHit> &root_hits, const std::vector<int> &seed_risers,
                     double root_tol, bool on_crossing,
                     const std::function<void(int)> &on_after_fire, std::vector<int> &fired_events,
                     std::vector<held::HeldEventFireInfo> *fire_records) {
        return held::Firing(run_, {t_now, x, scheduled_stops, root_hits, seed_risers, root_tol,
                                   on_crossing, on_after_fire, fired_events, fire_records})
            .fire();
    }

    // Leaves the events' state for a run that goes on from `final_t`.
    void publish_carry(double final_t);

  private:
    held::EventNow now_of(int ei) const;
    void sync_event_roots() {
        if (run_.roots.runtime != nullptr)
            run_.roots.runtime->sync_directions();
    }

    Impl &impl_;
    const double t_start_;
    held::EventRun run_;
};

} // namespace bngsim
