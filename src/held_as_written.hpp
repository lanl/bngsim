// The switches of a held run as a row, or the events of an instant, read them.

#pragma once

#include "bngsim/held.hpp"
#include "held_engine.hpp"
#include "held_schedule.hpp"
#include "integrator.hpp"

#include <functional>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// On an instant the run holds the side of each switch past it, and a row there reads each as its
// condition gives it at that instant, which can be the side before (HeldInstant::row_flips). This
// sets the slots as a row reads them, and sets them back after.
class AsWritten {
  public:
    // `sched`: the run's stops, which are told what the run takes.
    AsWritten(Integrator &integ, Host &host, const HeldPlan &plan, StopSchedule &sched,
              double t_start)
        : integ_(integ), host_(host), plan_(plan), sched_(sched), t0_(t_start),
          flips_(plan.start_row_flips), t_(t_start),
          flipped_at_(plan.start_row_flips.empty() ? -never_again : t_start) {}

    // The run has taken the instant `in` (null for a stop with none).
    void took(const HeldInstant *in);

    // A replan at `t` has set the slots an event moved: a row there reads them as their
    // conditions give them with what the event wrote (rr.row_flips), else where they are now.
    void replanned(double t, const HeldRescheduleResult &rr);

    // Records row `i` at `t`, where the integrator stands.
    void row(int i, double t);

    // Fires the events of an instant (Host::fire_events), which read each switch as a row there
    // reads it (#2388): SBML reads an event at the time it fires, where `time > 2` at 2 is false
    // though the run has taken the side past it (G7 step 2). What runs after each fire (G7 step 4)
    // sees the slots as the run holds them, and the run goes on from those.
    //
    // Where that is not how the run holds them, they are read once more a double later, past the
    // crossing (read_again_at): a trigger such a switch turns true fires there (D17). So does one
    // that is on its threshold at a bend and leaves it there, as `max(0, time - 2) > 0` does.
    bool fire(double t, const std::vector<HeldEventStop> &stops, const std::vector<RootHit> &hits,
              const std::vector<int> &seeds, double root_tol, bool on_crossing,
              const std::function<void(int)> &after_fire, std::vector<int> &fired,
              std::vector<HeldEventFireInfo> *records);

    // The same for the events at the start, which `read` reads: what it returns.
    bool read_at_start(const std::function<bool()> &read);

    // When the events are to be read once more, or never_again.
    double read_again_at() const { return read_again_at_; }

  private:
    // Sets the slots as a row at `t` reads them, keeping in back_ what they held: false, with
    // nothing set, where it reads them as they are.
    //
    // It reads the slots of flips_, and the switches that read them as they read them there: each
    // dependent slot, and each rooted slot by its condition at the row's state (`max(dose, X)`
    // beside `dose`'s `time <= 2` at 2), as at an instant (G7 step 2) but as written, as the
    // previous engine reads a row. A row at the start or at an instant with no flips_ reads its
    // rooted slots so too: one on its own surface there was set to the side past it (G9), where its
    // condition gives the side before (`floor(15*X)` at X = 1 falling).
    bool set(double t, const double *x);
    void set_back();
    // Tells the host the bends the state is on the surface of, with what the run holds in them
    // (Host::hold_bends), after set() has returned `is_set`.
    void hold_bends(bool is_set, double t, const double *x);
    // Puts in rooted_ each rooted slot whose condition at (t, x) gives another value.
    void rooted_at(double t, const double *x);

    // Tells the host the events that read the state and are not to be read as turned at `t`, on the
    // branches set: the switches that turn there leave such a trigger as it was, and what it reads
    // between two of them is the rounding of when they turn. `sin(2*pi*time/24) > 0` and `time % 24
    // < 12` both turn at 12, and a trigger on one without the other does not fire there. One that
    // is the same whichever side the rounded switches are on (`time == 12`) is read as it is.
    void hold_between_turns(double t);

    // The same at the start, where a switch holds another value there than past it: false, with
    // nothing told, where none does. The host is told how each event that reads the state reads
    // just past the start, on the branches set, as the run this one goes on from left it. That run
    // ended on the switch and has taken its turn (`cos(2*pi*time/12) > -0.5` turns on at 8, and is
    // false at 8 by rounding).
    bool hold_as_past_the_start();

    Integrator &integ_;
    Host &host_;
    const HeldPlan &plan_;
    StopSchedule &sched_;
    const double t0_;
    std::vector<HeldFlip> flips_; // what a row at t_ reads, t_ the instant last taken
    double t_;
    double flipped_at_; // where the run last flipped a switch the plan schedules, a bend's too
    double read_again_at_ = never_again;
    std::vector<HeldFlip> back_;
    std::vector<HeldFlip> rooted_;
    std::vector<double> u_;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
