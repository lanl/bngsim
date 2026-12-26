// The integrator under the steady-state solver's march (steady_state.cpp), and the held engine as
// that solver is given it (issue #2058).
//
// The march, the ladder of Newton attempts, the criteria and the run test are the solver's own.
// What they ask of an integrator is here: SteadyStepper takes one step at a time from the state it
// holds. Today's engine has one in steady_state.cpp, over CVODE. The held engine has another
// (held_march.cpp), which goes through held::run's loop, so a crossing on the way to rest is a
// crossing (contract G12).

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace bngsim {

struct SteadyStateOptions;

class SteadyStepper {
  public:
    enum class Step : std::uint8_t {
        Failed, // the integrator gave up
        Took,   // one internal step
        Root,   // stopped at a crossing, where restart_on_root() is to be called
        Stop,   // stopped at the time stop_at() gave
    };

    virtual ~SteadyStepper() = default;

    // The time and the state it stands at. The pointer is good for the stepper's life, and the
    // caller may write another state through it, to then call put_back().
    virtual double time() const = 0;
    virtual double *state() = 0;

    // The steps that follow end at `t` at the latest.
    virtual void stop_at(double t) = 0;
    virtual Step step() = 0;

    // Starts again from the state it stands at, with no history. False where it cannot.
    virtual bool restart() = 0;
    // The same after the caller wrote another state.
    virtual bool put_back() = 0;
    // After Step::Root. False where it cannot go on.
    virtual bool restart_on_root() = 0;
    // The crossings restart_on_root() was called at, and whether it has stopped looking for more.
    virtual int roots() const = 0;
    virtual bool roots_dropped() const = 0;

    // The switches a clock turns: how many have been taken, and whether one the right-hand side
    // reads is still to come before the end, so that no state before it is at rest.
    virtual long scheduled_taken() const { return 0; }
    virtual bool scheduled_ahead() const { return false; }

    // Over the stepper's life, its restarts included.
    virtual long steps() const = 0;
    virtual long rhs_evals() const = 0;

    // How often one step may fail its error test before the integrator gives up.
    virtual void allow_error_test_failures(int n) = 0;
    // Retry a right-hand side that is not finite on the clamped state, as the time course does
    // (issue #135).
    virtual void clamp_nonfinite() = 0;
};

// The held engine, for a model that is a held copy. Its right-hand side reads branch slots, which
// are the model's own parameters, and so one set for the whole solve: the engine says on which
// branches the solver's evaluations are, and moves them.
class SteadyMarchEngine {
  public:
    // The branches a state is on, and where it slides along a surface, what holds it there.
    class Standing {
      public:
        virtual ~Standing() = default;
    };

    virtual ~SteadyMarchEngine() = default;

    // One that marches from the state the model's species hold, for at most twice `opts.max_time`.
    virtual std::unique_ptr<SteadyStepper> stepper(const SteadyStateOptions &opts) = 0;

    // Changes each time the branches or the slide do, so that a reader's copy of the parameters is
    // taken again.
    virtual std::uint64_t generation() const = 0;

    // Whether the state slides along a surface, and the flows it then has, which are no branch's.
    virtual bool sliding() const = 0;
    virtual void flows(const double *y, double *f) = 0;

    // Where the evaluations stand, to come back to.
    virtual std::shared_ptr<const Standing> standing() const = 0;
    virtual void stand(const std::shared_ptr<const Standing> &at) = 0;
    // Stands on the branches a run from `y` starts on. Whether a clock turns a switch the
    // right-hand side reads after that, before a march from `y` would end.
    virtual bool stand_at_start(const double *y, const SteadyStateOptions &opts) = 0;
    // Stands on the branches the signs of the surfaces give at `y`, and says whether they were
    // those the right-hand side was read on. A surface `y` is on, to within the root finder's
    // tolerance, agrees with either.
    virtual bool agree_at(const double *y) = 0;
    // Sets every switch as its condition gives it at `y`, for the outputs there, until stand().
    virtual void as_written(const double *y) = 0;
};

} // namespace bngsim
