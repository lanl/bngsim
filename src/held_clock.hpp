// The roots of a held run that read the time alone (contract D11), searched ahead of the run.

#pragma once

#include "cvode_impl.hpp"
#include "held_clock_search.hpp"
#include "held_roots.hpp"

#include <optional>
#include <vector>

namespace bngsim {

struct HeldSolver;

// They are the conditions on the time whose crossings the planner could not list. Nothing about
// the state moves them, so one look at a function serves every step up to where the look ended,
// and past a restart too, unless a parameter it reads has changed there.
class CvodeSimulator::Impl::HeldClock {
  public:
    using Crossing = held::ClockSearch::Crossing;

    // The run goes from `t0` to `t_end`. `sens`: its columns, null in a plain run.
    HeldClock(Impl &impl, const HeldSolver &solver, const HeldRootRuntime &roots,
              const SensitivityState *sens, double t0, double t_end);

    // The run has restarted, or a root has been handled.
    void inputs_may_have_changed();

    // The first crossing of root function `j` after `a`, up to `b`: the first double at which it
    // is off the `side` it is on at `a`, or, where it is at zero there (`side` 0), on the wrong
    // side of its branch. Null where there is none by the run's end. No stretch narrower than
    // `narrowest` is looked at again.
    std::optional<Crossing> first(int j, double a, double b, double side, double narrowest);
    // The same between two places it reads `g_a` and `g_b` at.
    std::optional<Crossing> between(int j, double a, double g_a, double b, double g_b, double side,
                                    double narrowest);
    bool is_off(int j, double side, double g) const {
        return side != 0.0 ? g * side <= 0.0 : roots_.is_wrong_side(j, g);
    }

  private:
    struct Function {
        const HeldRootRuntime::RootEntry *root = nullptr; // or null where it is an event's
        const HeldRootRuntime::EventRootEntry *event = nullptr;
        int boundary = 0;
        const NetworkModel::ReadPlan *reads = nullptr;
        // How far it has been searched from its `side`, with what `inputs`, how many cells the
        // next look takes in, and the crossing found.
        double side = 0.0;
        std::vector<double> inputs;
        bool inputs_checked = false;
        double until = 0.0;
        std::size_t cells = 0;
        std::optional<Crossing> found;
    };
    bool still_good(Function &f, double a, double side);
    std::vector<double> inputs_of(const Function &f) const;
    void begin(Function &f, double a, double side);
    void look_on(int j, Function &f, double b, double narrowest);
    double read(const Function &f, double t);
    held::ClockSearch search(int j, const Function &f, double side, double narrowest);

    Impl &impl_;
    const HeldSolver &solver_;
    const HeldRootRuntime &roots_;
    const SensitivityState *sens_;
    const double t_end_;
    const double cell_;               // the widest between two places a function is read at
    std::vector<Function> functions_; // one a root function; those that read the state unused
};

} // namespace bngsim
