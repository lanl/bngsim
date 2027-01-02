// The switches that the events of a held run read with the state at rest on their surface (contract
// G9).
//
// Where a state comes to rest on a surface, `A' = k*(2 - A)` on `A < 2`, rounding decides which
// side of it the run has the state on. RestOnSurface (held_roots.cpp) refuses the run where a rate
// law jumps there. An event can read such a switch too, and what it assigns, when it fires, how
// long it waits and what it goes before would then be set by rounding. So the event is read with
// the state a rounding to each side of the surface, and the run is refused by name where the two
// differ. One that reads several is read with their sides combined: of `A < 2 || B < 2` with both
// below, the other side of one of them changes nothing.
//
// A state is at rest on a surface where it has come from off it, no slide holds it there, and its
// flow does not take it on past it. That is asked only where an event is about to act, and, of a
// trigger, at the end of each step: `B > 5 && A < 2` can turn on one side of A's surface alone,
// where the run does not stop.

#pragma once

#include "held_flags.hpp"
#include "held_normal.hpp"
#include "held_roots.hpp"
#include "held_triggers.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// What the run has of an event, between two instants.
struct EventNow {
    bool turns = false; // its trigger is read off the state, and can fire it
    bool holds = false; // its trigger
    bool waits = false; // it has an execution waiting, which a trigger that falls calls off
};

class RestingReads {
  public:
    RestingReads(EventModel &model, const SolverSteps &solver, const HeldPlan &plan,
                 const Tolerances &tol, std::mt19937_64 &draws, double t_end)
        : m_(model), solver_(solver), plan_(plan), tol_(tol), draws_(draws), t_end_(t_end) {}
    void attach(const HeldRootRuntime *roots,
                const std::function<int(const std::string &)> &compile);
    // A solve for a steady state looks for a state at rest, and goes on from one.
    void stand_down() {
        surfaces_.clear();
        read_by_.assign(read_by_.size(), {});
        in_trigger_of_.assign(in_trigger_of_.size(), {});
    }
    bool any() const { return !surfaces_.empty(); }

    // ── Where the run goes ──────────────────────────────────────────────────

    // It starts at (t, x), and may go on from one that left `arrived`, which has where the state
    // came to each surface from, and `fell`.
    void begin(double t, const double *x);
    void take_over(const std::vector<std::pair<char, int>> &arrived, const std::vector<int> &fell,
                   double t, const double *x);
    std::vector<std::pair<char, int>> arrived() const;
    const std::vector<int> &fell() const { return fell_; }
    // It has come to (t, x), the end of a step or an output row: refuses a trigger that has turned
    // since it was last read, on one side of a surface alone.
    using Ask = std::function<EventNow(int ei)>;
    void look(double t, const double *x, const Ask &ask);
    // It has come to an instant at (t, x), at which nothing has changed yet. The triggers are
    // looked at a little before.
    void come_to_instant(double t, const double *x, const Ask &ask);
    // At an instant: its switches have turned, and the triggers are about to be read at (t, x);
    // they have been; an event is about to write there; and it has, and every species with a mark
    // in `written` has been set.
    void will_read(double t, const double *x);
    void have_read(double t, const double *x);
    void will_write(double t, const double *x);
    void wrote(const std::vector<char> &written, double t, const double *x);

    // ── What an event does there ────────────────────────────────────────────
    // Each refuses the run where that is another thing on another side.

    // Its trigger held `was` and reads `now`.
    void refuse_a_turn(int ei, bool was, bool now, bool waits, double t, const double *x);
    // What it assigns, of its assignments `which`.
    void refuse_values(int ei, const std::vector<std::size_t> &which, double t, const double *x);
    void refuse_delay(int ei, double t, const double *x);
    // Whether its trigger holds as its delay ends.
    void refuse_lapse(int ei, double t, const double *x);
    // Which go first, as `first` reads them where the model is.
    void refuse_order(const std::function<std::vector<std::size_t>()> &first, int ei, double t,
                      const double *x);

  private:
    struct Surface {
        const HeldEventRead *read = nullptr;
        int residual_id = -1;
        int gt_id = -1;
        std::vector<int> gx_ids;
        // Of a residual that is a sum of species with constant factors: the factors, and the rest
        // of it, which changes at an instant alone.
        std::vector<int> species;
        std::vector<double> factors;
        std::optional<double> rest;
        std::vector<std::size_t> gates; // what else its triggers turn on, of gate_ids_

        char arrived = 0;     // the state has been off it since the model put it there
        double g_start = 0.0; // the residual at the start of the run
        double g = 0.0;       // and now,
        double band = 0.0;    // which the tolerances leave it
        int past = 0;         // the sign of it past the surface from where the state came, if known
        bool off = false;     // the state is off it,
        bool near = false;    // or within the band of it, having arrived
        bool was_near = false; // as the triggers were last read
    };
    using On = std::vector<Surface *>;
    // The state beside some surfaces, and the slots there. Bit k of a corner is set where it is
    // above the k-th.
    struct Sides {
        std::vector<std::uint64_t> corners;
        std::vector<std::vector<double>> x;
        std::vector<std::vector<double>> branches;
    };

    // ── Where the state is ──────────────────────────────────────────────────
    void put_reads_at(double t, const double *x);
    HeldNormal normal_at(const Surface &s, double t, const double *x);
    void survey(double t, const double *x);
    void measure(Surface &s, const double *x);
    void forget_rests();
    std::vector<int> gates_at(double t, const double *x);
    std::vector<int> may_have_turned(double t, const double *x);
    bool a_gate_moved(const Surface &s, double t, const double *x);
    bool any_near() const;
    void remember(double t, const double *x);
    std::vector<double> slots() const;
    bool slides_on(const Surface &s) const;
    bool at_rest(const Surface &s, double t, const double *x);
    bool dies_away_there(const Surface &s, double t, const double *x);
    bool is_carried_over(const Surface &s, const HeldNormal &n, double t, const double *x);
    void flows(double t, const double *x, std::vector<double> &f);
    std::vector<double> moved_on(double t, const double *x, double dt);
    // The surfaces near the state that event `ei` reads, or its trigger; and of some, those the
    // state is at rest on.
    On near_of(int ei, bool in_trigger);
    On at_rest_of(const On &near, double t, const double *x);

    // ── The sides ───────────────────────────────────────────────────────────
    bool put_beside(const Surface &s, int way, double t, std::vector<double> &x);
    bool sides_of(const On &on, double t, const double *x, Sides &out);
    void set_slots(const On &on, double t, Sides &sides);
    void at_each_corner(const On &on, double t, const double *x,
                        const std::function<void(std::size_t)> &read);
    void leave_at(double t, const double *x);

    // ── What an event reads ─────────────────────────────────────────────────
    std::vector<char> trigger_at(int ei, const On &on, double t, const double *x);
    // Whether the trigger turns otherwise on a side than in the run: 1 where it rises, -1 where it
    // falls, 0 for neither.
    int turns_apart(int ei, const On &on, bool was, bool now, bool at_instant, double t,
                    const double *x);
    void refuse_a_turn(int ei, On on, bool was, bool now, bool waits, bool at_instant, double t,
                       const double *x);
    bool does_something(int ei, const On &on, double t, const double *x);
    bool only_sets_flags(int ei, Surface &s, double t, const double *x);
    [[noreturn]] void refuse(const On &on, const Surface &s, int ei, double t,
                             const std::string &what) const;

    EventModel &m_;
    const SolverSteps &solver_;
    const HeldPlan &plan_;
    const Tolerances tol_;
    std::mt19937_64 &draws_;
    const double t_end_;
    const HeldRootRuntime *roots_ = nullptr;
    std::vector<Surface> surfaces_;
    // What else their triggers turn on (HeldEventRead::gates), and its signs as last read.
    std::vector<int> gate_ids_;
    std::vector<int> gates_;
    std::optional<std::vector<char>> moved_gates_; // which have moved by this instant, once asked
    // What all those expressions read of the model, and the parameters that it writes.
    NetworkModel::ReadPlan reads_;
    std::vector<int> written_;
    // By event, those it reads, and those its trigger does.
    std::vector<std::vector<std::size_t>> read_by_;
    std::vector<std::vector<std::size_t>> in_trigger_of_;
    std::vector<double> f_; // the flows where the run is, once asked for
    // Where the triggers were last read, with the slots that the run had.
    double t_last_ = 0.0;
    std::vector<double> x_last_;
    std::vector<double> slots_last_;
    bool before_ = false; // what is read now is read as of then
    // By event, 1 + the surface its trigger fell on by rounding, the state at rest there, or 0.
    std::vector<int> fell_;
    std::map<int, Flags> flags_; // of the events asked of
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
