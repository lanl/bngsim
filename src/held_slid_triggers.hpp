// The events' triggers while a plain held run slides along a surface (contract G8, issue #2057).

#pragma once

#include "bngsim/held.hpp"
#include "cvode_impl.hpp"
#include "held_normal.hpp"
#include "held_screen.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace bngsim {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// A run that slides along a surface is on it, and its state is so only to within a rounding, or, on
// a surface that is not flat, a small part of its tolerance: read off the state, `X*Z > 1` turns
// from step to step, and an event would fire each time. While the run slides, the comparisons of a
// trigger whose surface is the one slid along (`X*Z > 1`, `2*X*Z >= 2`) give what they give on it,
// and the rest of the trigger is read as ever.
//
// Where a slide ends the flow that takes the state off the surface has only just turned, and the
// state leaves with next to no speed. Those comparisons give what they give on the side it leaves
// for until it is off the surface by more than its tolerance, or comes to it again.
class SlidTriggers {
  public:
    using Compile = std::function<int(const std::string &)>;

    SlidTriggers(NetworkModel &model, const HeldSolver &solver, const HeldPlan &plan,
                 Compile compile);

    // The run slides, from (t, x), along `surface`, whose residual there is `on` from `boundary`.
    void begin(double t, const double *x, int surface, const HeldNormal &on, double boundary);
    // It slides along it no more, and goes to `side` of it, 0 where an event has moved it off.
    void end(int surface, int side);
    // The run has crossed `surface`, or come to it again.
    void come_to(int surface);

    // The expression to read for event `ei`'s trigger where the model stands; -1 for the trigger as
    // written. As a root function reads it on a step, and as the events of an instant read it: one
    // may have moved the state off the surface since.
    int on_a_step(int ei);
    int at_an_instant(int ei);

    // How far the state is on `side` of the surface `surface`, by the comparison that has it the
    // least far. Infinite where there is none.
    double least_on_side(double t, const double *x, int surface, int side);

  private:
    struct Comparison {
        int residual_id = -1;
        int gt_id = -1;
        std::vector<int> gx_ids;
    };
    // A comparison that has a surface slid along for its own.
    struct Match {
        std::size_t root = 0; // into HeldPlan::event_roots
        std::size_t comparison = 0;
        int surface = -1;
        int way = 1;       // -1 where its residual falls as the surface's rises
        double band = 0.0; // how far from 0 its residual may be for the state to be on it
        int side = 0;      // of the comparison's residual, once the state has left the surface
    };
    // The comparisons of a trigger that are read as on a side of their surfaces or on them, and
    // those of them that hold.
    struct Reading {
        std::uint64_t given = 0;
        std::uint64_t holds = 0;
        bool operator<(const Reading &o) const {
            return given != o.given ? given < o.given : holds < o.holds;
        }
    };

    void compile_comparisons();
    void at(double t, const double *x);
    HeldNormal read(std::size_t root, std::size_t comparison);
    double residual(const Match &m) const;
    int expression(std::size_t root, const Reading &reading);
    template <class IsRead> int read_trigger(int ei, IsRead is_read);
    template <class Which> void forget(Which which);

    NetworkModel &model_;
    const HeldSolver solver_;
    const HeldPlan &plan_;
    const Compile compile_;
    std::vector<int> root_of_;                         // by event; -1 for none
    std::vector<std::vector<Comparison>> comparisons_; // by root, once the run has slid
    std::vector<Match> matches_;
    std::map<std::pair<std::size_t, Reading>, int> compiled_;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim
