// The events' triggers where the state is on their threshold: which side of it the run takes them
// to be on (issue #2056).

#pragma once

#include "held_comparisons.hpp"
#include "held_triggers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// The event roots of a held run, by event.
class EventRoots {
  public:
    using Entry = HeldRootRuntime::EventRootEntry;

    EventRoots(const HeldPlan &plan, int n_events);

    HeldRootRuntime *runtime = nullptr;

    // The compiled root of event `ei`, null where it has none, and what the plan has of it.
    const Entry *of(int ei) const;
    const HeldEventRoot &planned(int ei) const {
        return plan_.event_roots[static_cast<std::size_t>(index_[static_cast<std::size_t>(ei)])];
    }

  private:
    const HeldPlan &plan_;
    std::vector<int> index_; // by event, into HeldPlan::event_roots; -1 for none
};

// The residuals of the rooted events where the run is, at (t, x).
class EventResiduals {
  public:
    EventResiduals(EventModel &model, const EventRoots &roots, const Tolerances &tol,
                   double root_tol, double t, const double *x)
        : m_(model), roots_(roots), tol_(tol), root_tol_(root_tol), t_(t), x_(x) {}

    double of(int ei) const;
    // Its rate along the flows, 0 where it has no residual. Where that is 0, the residual a root
    // tolerance on, whose sign is the side the state goes to.
    double drift(int ei);
    // The same of a residual at `g`, which `read` gives where the model stands.
    double drift(const HeldNormal &g, const std::function<double()> &read);
    // How far from its zero rounding alone can have a residual at `g`, and the solver's error.
    double rounding(const HeldNormal &g) const;
    double error(const HeldNormal &g) const;
    // The flows, along the surfaces the run slides on, worked out where they are first asked for.
    const std::vector<double> &flows();
    void forget_flows() { flows_.clear(); }

  private:
    double a_little_on(const std::function<double()> &read);

    EventModel &m_;
    const EventRoots &roots_;
    const Tolerances &tol_;
    const double root_tol_;
    const double t_;
    const double *x_;
    std::vector<double> flows_;
};

// The comparisons of the triggers whose surface the state is on, each on the side the flow takes
// the state to.
//
// An event fires where its trigger turns true, and the state is then on the threshold, or beside it
// by a rounding error, on either side. A state that crosses slowly is there for many steps, and a
// run that ends at the crossing leaves it there for the next. Read off the state, the trigger would
// turn back and forth, and the event would fire each time. So a trigger that has turned stands as
// it is until the state is off the threshold by more than rounding, or an event moves it. Then it
// is read off the state again.
//
// One that is off it by less than the solver's error can come back over it by that error alone,
// against the flow. That is no crossing, and the trigger stands through it too.
class CrossingSides {
  public:
    explicit CrossingSides(EventModel &model) : m_(model) {}
    void attach(HeldRootRuntime *roots);

    // Whether there is any, the roots of the triggers that have one, by HeldPlan::event_roots, and
    // whether the trigger of event `ei` has one.
    bool any() const { return !roots_with_one_.empty(); }
    const std::vector<std::size_t> &roots() const { return roots_with_one_; }
    bool has(int ei) const { return of(ei) != nullptr; }
    // Whether it has one of a hit of its root at the instant that is read.
    bool was_hit(int ei) const;
    // Adds those of event `ei` to the comparisons `given`, where the model stands.
    void add_to(int ei, HeldComparisons::Given &given) const;
    // What to add to the residual of event `ei` for its zero to be where the state is off the
    // side it is on. 0 where the trigger has no side, or is more than one comparison.
    double residual_moved_by(int ei) const {
        const std::vector<Side> *those = of(ei);
        if (those == nullptr || !those->front().is_kept ||
            !comparisons().is_whole(static_cast<std::size_t>(root_of(ei))))
            return 0.0;
        return those->front().side * those->front().band;
    }

    // ── At an instant ───────────────────────────────────────────────────────

    // Starts a read at (t, x), where the model is.
    void begin_read(double t, const double *x);
    // Puts trigger `ei`, whose root was hit at the instant `at`, on the side the flow takes the
    // state to, where it is `holds` there.
    void take_at_a_hit(int ei, bool holds, EventResiduals &at) { take(ei, holds, at, true); }
    // Keeps trigger `ei`, whose root was hit at the instant `at`, on a side the state has come back
    // from against the flow.
    void keep_against_the_flow(int ei, EventResiduals &at);
    // Lets go of the sides of trigger `ei` where an event has moved its residual, or has written
    // what the trigger reads (`written`) and left a state that does not go to that side: before it
    // and after, `piecewise(X, Y < 0.6, 0) - 2` is -2 at Y = 0.6 and at Y = 1.6.
    void let_go_if_moved(int ei, EventResiduals &at, bool written);
    // The run goes on from the instant `at`, or starts there, with trigger `ei` as it `holds`: the
    // trigger keeps that value for as long as the state is on its threshold, where the flow takes
    // the state to the side that gives it.
    void settle(int ei, bool holds, EventResiduals &at);
    void let_go_of(int ei);

    // ── On the way ──────────────────────────────────────────────────────────

    // Notes those whose surface the state is off where the model stands, the end of a step, and
    // lets go of them, once the run goes on from there: the step is looked at with them until then.
    void note_those_off();
    void let_go_of_those_off();

    // ── From run to run ─────────────────────────────────────────────────────

    // Those of a run that ends where the model stands, for the next.
    void leave_to_the_next(std::vector<NetworkModel::CarriedSide> &carried) const;
    // Takes over the comparisons that the last run left on their surface at the instant `at`, but
    // where the state or the surface has been set since. Each is on the side the flow takes the
    // state to now, which a parameter set since can have turned round.
    void take_over(const std::vector<NetworkModel::CarriedSide> &carried, EventResiduals &at);

  private:
    static constexpr double never = -std::numeric_limits<double>::infinity();

    struct Side {
        std::size_t comparison = 0;
        int side = 0;          // of its surface: 1 above it and -1 below it
        double residual = 0.0; // where it was last read
        // Once the run has gone on it is kept (`is_kept`), and the comparison has it, while the
        // residual is no further from 0 than `band`. It is let go of where that is off by more than
        // `reach`, the solver's error.
        double band = 0.0;
        double reach = 0.0;
        bool is_kept = false;
        // A hit of the root finds the state on the surface, however far off its residual is, for
        // one that steps has none in between: the time it is so at. An instant is read again a
        // double later, where only the time has moved on.
        double hit_at = never;
        bool is_off = false; // note_those_off()
    };

    const HeldComparisons &comparisons() const { return *roots_->comparisons; }
    int root_of(int ei) const {
        return roots_ != nullptr && roots_->comparisons != nullptr ? comparisons().root_of(ei) : -1;
    }
    // Those of the trigger of event `ei`, null where it has none. Hundreds of triggers can stay on
    // their thresholds, and every step reads each one's, so none looks through the others'.
    const std::vector<Side> *of(int ei) const {
        const int k = any() ? root_of(ei) : -1;
        if (k < 0 || sides_[static_cast<std::size_t>(k)].empty())
            return nullptr;
        return &sides_[static_cast<std::size_t>(k)];
    }
    double residual(std::size_t root, const Side &one) const {
        return comparisons().residual(root, one.comparison);
    }
    bool is_within(std::size_t root, const Side &one, double how_far) const {
        return one.hit_at == m_.model.current_time() ||
               (one.is_kept && std::fabs(residual(root, one)) <= how_far);
    }
    bool take(int ei, bool holds, EventResiduals &at, bool hit);
    void put(std::size_t root, std::vector<Side> sides);
    template <class Which> void let_go(std::size_t root, Which which);
    void list(std::size_t root);

    EventModel &m_;
    HeldRootRuntime *roots_ = nullptr;
    std::vector<std::vector<Side>> sides_;    // by root
    std::vector<std::size_t> roots_with_one_; // in order
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
