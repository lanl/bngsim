// The events' triggers while a plain held run slides along a surface (contract G8, issue #2057).

#pragma once

#include "bngsim/held.hpp"
#include "cvode_impl.hpp"
#include "held_comparisons.hpp"
#include "held_normal.hpp"
#include "held_roots.hpp"
#include "held_screen.hpp"

#include <cstddef>
#include <functional>
#include <vector>

namespace bngsim {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// A run that slides along a surface is on it, and its state is so only to within a rounding, or, on
// a surface that is not flat, a small part of its tolerance: read off the state, `X*Z > 1` turns
// from step to step, and an event would fire each time. So the comparisons of a trigger that the
// state's place off the surface moves alone, those whose residual changes in the same direction,
// are read where the state would be were it on it. `X*Z > 1` and `2*X*Z >= 2` then give what they
// give on their own surface. So does `T > 20` where T slides along a set point of 20, until the set
// point moves on, or an event moves it. The rest of the trigger is read as ever.
//
// Where a slide ends the flow that takes the state off the surface has only just turned, and the
// state leaves with next to no speed. The comparisons with that surface give what they give on the
// side it leaves for until it is off the surface by more than its tolerance, or crosses it again.
class SlidTriggers {
  public:
    using Flows = std::function<std::vector<double>()>;

    SlidTriggers(NetworkModel &model, const HeldSolver &solver, const HeldRootRuntime &roots);

    // The run slides along `surface` from (t, x), which is on it. `moves`, by species: 0 for one
    // that stands still there on either side.
    void begin(double t, const double *x, int surface, double boundary,
               const std::vector<char> &moves);
    // It slides along it no more from (t, x), and goes to `side` of it, 0 where an event has moved
    // the one off the other. `flows` gives those it goes on with.
    void end(double t, const double *x, int surface, int side, const Flows &flows);
    // The run has come to `surface` at (t, x), and goes to `side` of it. Where that is the side it
    // left it for, it came by an error of the solver's, against the flow, and has not left it.
    void come_to(double t, const double *x, int surface, int side);
    // It has gone on to (t, x): a surface that is off by more than its tolerance it has left.
    void go_on_to(double t, const double *x);

    // Whether any comparison is read so.
    bool any() const { return !matches_.empty(); }
    // Those of event `ei`'s trigger, where the model stands.
    HeldComparisons::Given given(int ei) const;

    // How far the state is on the side it left `surface` for, by the comparison that has it the
    // least far. Infinite where there is none.
    double least_on_side(double t, const double *x, int surface);

    // The comparisons read so, for a run that goes on from this one: it takes those it has the
    // surface of once it has begun the slides again, and CrossingSides::take_over the others.
    std::vector<NetworkModel::CarriedSide> sides() const;
    void take(const NetworkModel::EventCarry &carry);

  private:
    // A comparison read off a surface the run slides along, or has left.
    struct Match {
        std::size_t root = 0; // into HeldPlan::event_roots
        std::size_t comparison = 0;
        int surface = -1; // -1 where the state has left it and it is not the comparison's own
        double boundary = 0.0;
        // Once the state has left: the side of the comparison's residual it went to, and how far
        // from 0 that may be for the state to be beside the surface still.
        int side = 0;
        double band = 0.0;
    };
    // Where the model's state has a comparison during a slide.
    struct Place {
        HeldNormal own;     // the comparison's residual,
        HeldNormal of;      // and that of the surface slid along,
        double ratio = 0.0; // of whose partials in the state its own are this many times
        double tolerance = 0.0;
        double rounding = 0.0;
        double size = 0.0;
        // The side of the comparison's own surface the state is on, 0 where it is on it.
        int side() const;
    };

    const HeldComparisons &comparisons() const { return *roots_.comparisons; }
    void at(double t, const double *x);
    HeldNormal read_surface(int surface, double boundary) const;
    double residual(const Match &m) const { return comparisons().residual(m.root, m.comparison); }
    Place place(const Match &m) const;
    void leave(Match &m, int side, const Flows &flows);
    template <class Which> void forget(Which which);

    NetworkModel &model_;
    const HeldSolver solver_;
    const HeldRootRuntime &roots_;
    std::vector<Match> matches_;
    // The species a comparison and its surface read, as the model has them.
    mutable std::vector<double> x_;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim
