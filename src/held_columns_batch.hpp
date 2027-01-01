// All that changes at one instant of a run with sensitivity columns, as one batch (contract G7):
// the scheduled flips, the state's crossings, the events, and the columns' jump over all of them.

#pragma once

#include "bngsim/held.hpp"
#include "crossing_record.hpp"
#include "held_column_jump.hpp"
#include "held_engine.hpp"
#include "held_event_jump.hpp"
#include "held_followers.hpp"
#include "held_loop.hpp"
#include "held_order.hpp"
#include "held_schedule.hpp"
#include "held_settle.hpp"
#include "integrator.hpp"

#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

class ColumnsBatch {
  public:
    // What changes at `t`: the scheduled stop there (null for none), the roots `hits` found there
    // to within `root_tol`, and the events due. `next` is the stop after it.
    ColumnsBatch(Loop &loop, double t, const Stop *stop, const std::vector<RootHit> &hits,
                 double root_tol, const Stop *next);

    void apply();

  private:
    friend class EventJump;
    friend class TiedFires;

    // ── The switches (src/held_columns_batch.cpp) ───────────────────────────

    // Reads the run as it arrives, refuses a branch marked not finite there (D8), and finds how
    // fast each surface hit is crossed.
    void arrive();
    void read_flows_before();
    // The clocks have been moved onto the instant: reads the flows before it there, and the columns
    // with them, one in a moving frame being its frame's less what the flows add to it. Where the
    // flows have no value there, the pulse's end having rounded past it, both stay as they were
    // read.
    void read_where_the_clocks_landed();
    void find_crossing_speeds();
    // Refuses the run where a rate reads a surface crossed at a pole or a jump of its residual.
    void refuse_a_leap(int surface) const;
    void flip_scheduled(); // G7 step 2, with settle()
    void settle();
    // Two surfaces classified together (G9) whose crossings a column moves apart: which is crossed
    // first decides the trajectory, though one of the two may have kept its branch.
    void check_coupled_crossings();
    // How fast the crossings of this instant move in column `j`, for a switch that flips because
    // they did; `ambiguous` where they move apart.
    double driving_tau(int j, bool &ambiguous) const;
    // Gives each rooted flip its τ, and lists all flips of the instant.
    void list_flips();
    std::vector<double> tau_of_root_flip(const HeldFlip &fl, int surface, bool is_jump);
    bool is_jump(int surface, int slot) const;
    // Whether the flows are the same on both sides of `surface` where the state is next to it, so
    // that the switches on it bend there though the plan lists a jump. Where the state has come to
    // rest on it, the columns' rates have to be the same as well.
    bool flows_meet_on(int surface);
    // Whether the columns' rates at `x` are the same with a surface's slots `below` it, `above` it
    // and as they are, `now`. A state that settles on the surface stays with the last, and where
    // `if(v > 0, v, 0) - if(v < 0, -v, 0)` is 0 on it, both off, its columns would stop there.
    bool columns_meet(const std::vector<double> &x, const std::vector<HeldFlip> &below,
                      const std::vector<HeldFlip> &above, const std::vector<HeldFlip> &now);
    // Lists the columns `speed` has no τ for.
    void add_no_tau(const RootTauInfo &speed);
    bool follows_another(int surface) const;

    // Whether the order of two crossings matters (D12, D15): of those at this instant, and of
    // those close to it.
    // The flips the state made here, those of one surface at a time.
    std::vector<Flips> flips_by_surface() const;
    void check_order_here();
    void check_order_nearby();
    void check_order(const double *x, const Flips &cur, const Flips &nbr);
    bool roots_flipped() const { return crossed && root_rhs && !root.empty(); }
    double band(double sigma_t) const;

    void jump_over_flips();
    // The flows on the branches now set, into `f_after`: by their one-sided limit, where settle()
    // gave one.
    void read_flows_after();
    // Hands the integrator the state and `s_after`, where `restart` or something it steps on
    // changed, `changed`.
    void finish(bool changed);
    // Keeps what later instants are checked against.
    void remember();

    // ── The events (src/held_event_columns.cpp) ─────────────────────────────

    void find_event_crossing_speeds();
    // Finds the surfaces the state stands just short of, for an event to be checked against.
    void find_crossings_ahead();
    Crossers who_crosses() const; // for a refusal to name
    void apply_with_events();
    void fire();
    // Finds what fires or turns because a switch does, here or just before (Followers).
    void find_followers();
    // The τ of event `ei`, fired here.
    const std::vector<double> &tau_of_event(int ei);
    std::vector<double> find_tau_of_event(int ei);
    void take_worked_out(std::vector<double> &found) const;
    void differentiate_fires();
    void read_flows_after_fires();
    // Gives a fixed time to the events that have no τ in a column, where they change nothing.
    void fix_the_time_of_empty_fires();
    void list_slots_moved();
    // Sets the slots of `flips` for a probe, and those that read them at `x`.
    void set_slots(const std::vector<HeldFlip> &flips, const std::vector<double> &x);
    // Sets every slot to what the run goes on with, after a probe.
    void set_back();
    void check_events_nearby();
    // The columns `tied` depend on whether the events of `last` come before what is here.
    void name_beside(const RecentEvents &last, const std::vector<int> &tied);
    void check_crossed_after(const RecentEvents &last);
    void check_fires_nearby();
    void check_fired_after(const RecentEvents &last);
    std::vector<int> events_fired() const; // those no other set off
    bool fires_without(int event, const RecentEvents &earlier) const;
    bool fires_commute(const RecentEvents &last) const;
    // Whether what the surfaces `surfaces` read differs between two states.
    bool moved_by(const std::vector<int> &surfaces, const std::vector<double> &x0,
                  const std::vector<double> &x1) const;

    Loop &loop;
    Integrator &integ;
    Host &host;
    ColumnsHost &cols;
    const HeldPlan &plan;
    const int n;
    const int nc;
    const Stop *const stop;
    const HeldInstant *const instant; // the scheduled one, null for none
    const bool scheduled;             // whether it flips a switch
    const double root_tol;
    const Stop *const next;
    const bool steps_on; // whether the run goes on past this instant
    std::vector<RootHit> switch_hits;
    std::vector<RootHit> event_hits;

    Arrival at;                    // the run before the batch
    std::vector<double> u_arrived; // each surface's residual before the scheduled flips
    std::map<int, RootTauInfo> crossings;
    bool crossed = false; // whether a surface was crossed, not only nearly touched
    double sigma_t = 0.0; // the largest uncertainty in where

    Flips sched;
    Flips root;
    Flips all; // sched, then root
    RootSettleInfo settled;
    bool sched_rhs = false;
    bool root_rhs = false;
    bool cells = false;       // a rooted slot changed
    std::vector<int> emptied; // SettledRoots::emptied
    std::vector<double> lim;
    bool has_lim = false;
    std::vector<int> at_a_tie; // the columns with no derivative here, by why (Host::refuse_columns)
    std::vector<int> no_tau;
    std::vector<int> one_sided; // ColumnsHost::note_one_sided
    Crossers beside; // what crossed just before or after, and ties with what crosses here

    // The events.
    std::map<int, HeldEventRootTau> event_crossings;
    std::set<int> searched; // the events whose crossing was searched for (HeldEventRootTau)
    double event_sigma_t = 0.0;
    std::vector<Flips> crossings_ahead;
    std::vector<int> fired;
    std::vector<HeldEventFireInfo> records;
    std::vector<char> held_before; // each event's trigger, before them
    bool any_fired = false;
    Changes after;
    Flips sources; // the switches whose own crossings are here or just before
    std::optional<Followers> followers;
    std::map<int, std::vector<double>> event_tau;
    std::vector<crossing::Fire> fires; // each record's, differentiated
    std::vector<FireInputs> inputs;    // and what they were differentiated with
    std::vector<std::size_t> primary;  // the fire each record's cascade began with
    std::vector<double> first_tau;     // of the first event fired
    Flips slots_moved;                 // every slot that changed here

    std::vector<double> x_after;
    std::vector<double> f_after;
    std::vector<double> s_after;
    bool restart;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
