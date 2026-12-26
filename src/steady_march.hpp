// The integrator under the steady-state solver's march (steady_state.cpp), and the held engine as
// that solver is given it (issue #2058).
//
// The march, the ladder of Newton attempts, the criteria and the run test are the solver's own.
// What they ask of an integrator is here: SteadyStepper takes one step at a time from the state it
// holds. Today's engine has one in steady_state.cpp, over CVODE. The held engine has another
// (held_march.cpp), which goes through held::run's loop, so a crossing on the way to rest is a
// crossing (contract G12).

#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace bngsim {

struct SteadyStateOptions;

// What ends a solve on the held engine: a refusal by name of a run it took (contract D6). Not a
// std::exception, which the solver takes for an attempt that failed, and goes on from.
struct RunRefused {
    std::exception_ptr why;
};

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
    // Whether a march that no longer settles is the integrator's failure, not the model's.
    virtual bool stall_is_a_failure() const { return roots() > 0; }

    // How many times a clock has turned a switch.
    virtual long scheduled_taken() const { return 0; }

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
        virtual bool same_branches(const Standing &other) const = 0;
    };

    virtual ~SteadyMarchEngine() = default;

    // One that marches from the state the model's species hold, and slides from there on where the
    // evaluations stand on a slide. Its marches are as long as the options say, which are to
    // outlive it. `quiet`: the caller tries again where it fails.
    virtual std::unique_ptr<SteadyStepper> stepper(const SteadyStateOptions &opts, bool quiet) = 0;

    // Changes each time the branches or the slide do, so that a reader's copy of the parameters is
    // taken again.
    virtual std::uint64_t generation() const = 0;

    // Whether the state slides along a surface, and the flows it then has, which are no branch's.
    virtual bool sliding() const = 0;
    virtual void flows(const double *y, double *f) = 0;

    // Where the evaluations stand, to come back to.
    virtual std::shared_ptr<const Standing> standing() const = 0;
    virtual void stand(const std::shared_ptr<const Standing> &at) = 0;
    // Stands on the branches a run from `y` starts on, on no slide.
    virtual void stand_at_start(const double *y, const SteadyStateOptions &opts, bool quiet) = 0;
    // Stands on the branches the signs of the surfaces give at `y`, and says whether they were
    // those the right-hand side was read on. A surface `y` is on, to within the root finder's
    // tolerance, agrees with either.
    virtual bool agree_at(const double *y) = 0;
    // Whether `holds` is true at `y` on each of the branches a clock has yet to put the run on,
    // with the switches that read the state on the side their signs give at `y`. A state that is at
    // rest only until the next of them is not at rest. Not asked of the branches it stands on.
    virtual bool on_all_ahead(const double *y, const std::function<bool()> &holds) = 0;
    // The `n` outputs `read` gives at `y`, with every switch as its condition gives it there, and
    // along a slide the blend of them a run's row has. Null where `read` gives none.
    virtual const double *outputs(const double *y, std::size_t n,
                                  const std::function<const double *()> &read) = 0;
    // Adds to `read_by`, by species, the species its rate reads through a switch's condition.
    virtual void add_reads(std::vector<std::vector<int>> &read_by) const = 0;

    // For the derivatives of a steady state, which on the surface of a switch are one side's.
    //
    // The surfaces `y` is on to rounding, or has gone past on the branches the engine stands on by
    // less than the root finder tells: of the switches the right-hand side reads (`in_rhs`), or of
    // the others. Each by its index, for the calls below.
    virtual std::vector<int> surfaces_at(const double *y, bool in_rhs) = 0;
    // What is 0 on the surface, at `y`; and its partials by the species, where they are asked for.
    virtual double surface(int r, const double *y, std::vector<double> *gradient) = 0;
    // Stands on the branches of one side of the surface, at `y` near it.
    virtual void stand_beside(int r, const double *y, bool above) = 0;
    // The surface, and those the state slides along, by the branch slots of their switches.
    virtual std::string name(int r) const = 0;
    virtual std::string name_of_the_slide() const = 0;
};

} // namespace bngsim
