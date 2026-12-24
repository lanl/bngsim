// The event triggers whose stops a held run places itself after a fire that moves them (HeldTimer,
// issue #2477).

#pragma once

#include "cvode_impl.hpp"
#include "held_engine.hpp"

#include <unordered_map>
#include <vector>

namespace bngsim {

// The timers of a plan, on the run's model. The plan places a trigger's stops from its crossings
// and from the sides it stands on between them (_held_plan.Planner._plan_lines). This places them
// by the same rules in the plain case, where each crossing stands well apart from the start, from
// the end and from the others, and leaves any other case to the plan.
class CvodeSimulator::Impl::HeldTimers {
  public:
    HeldTimers(Impl &impl, const HeldPlan &plan);

    // As held::Host::timer_stops.
    bool stops(double t_now, double t_end, const double *x, const std::vector<int> &triggers,
               std::vector<held::TimerStop> &out);

  private:
    struct Comparison {
        int time_id = -1;
        bool strict = false;
    };
    struct Timer {
        int trigger_id = -1;
        std::vector<Comparison> comparisons;
    };
    struct Crossing {
        double t = 0.0;
        bool strict = false;
    };

    // Lists in crossings_ those of `timer` in (t_now, t_end]. False where two times are not apart.
    bool find_crossings(const Timer &timer, double t_now, double t_end);
    bool holds(const Timer &timer, double t);
    // The side `timer` stands on between two of its crossings, read where the plan reads it. False
    // where the two reads differ, as they do where the plan missed a crossing.
    bool side_between(const Timer &timer, double a, double b, bool &side);
    bool place(int event_idx, const Timer &timer, double t_now, double t_end,
               std::vector<held::TimerStop> &out);

    NetworkModel &model_;
    std::unordered_map<int, Timer> timers_; // by event
    NetworkModel::ReadPlan reads_;
    std::vector<Crossing> crossings_;
};

} // namespace bngsim
