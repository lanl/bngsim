// bngsim/include/bngsim/held.hpp — what a held run is told before it starts
//
// Issue #2052, phase 3.5 of the integrator refactor (#1781), extended by issue
// #2055 (phase 3.8) for state switches and unbracketable time switches
// (contract D11 (a)). A held run integrates the held copy of a model (issue
// #2051), whose switches read one branch slot each, and flips a slot only at
// the instants its plan lists or at a located root crossing. The plan is worked
// out before the run from the model's crossing schedule (issue #2050) and
// switch table (issue #1922): see python/bngsim/_held_engine.py and
// docs/development/held-engine.md.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace bngsim {

// One slot set at an instant: slot `slot` of the held copy (in the order
// NetworkModel::set_branch_values takes them) takes `value`, the side its
// switch holds on just after the instant (contract G2, G7 step 2). `in_rhs`
// says the system reads the switch: the run restarts there. A switch only an
// output reads flips with no restart.
//
// `tau` is ∂t*/∂p of the crossing, one entry per column of a run with
// forward-sensitivity columns, in the run's order (its parameters, then its
// initial values): the schedule's exact dT/dp, plus, for a crossing on a
// counter clock, dT/dx(t_start) times the clock's rows of the columns where
// the run starts (contract D7); and 0 where the flip only bends the
// right-hand side, whose columns do not jump (contract G5). NaN in a column
// the crossing time has no derivative in. Empty where no column moves the
// crossing, and in a run with no columns.
//
// `moves` is the same ∂t*/∂p for a flip that bends the right-hand side as
// well as for one that jumps it: how fast the crossing moves with each
// column. The integrator reads it to carry a column across the edge of a
// power that is singular there, in a frame that moves with the edge
// (V = S + c·f, docs/development/sensitivity-terms.md §7). Empty where no
// column moves the crossing, and in a run with no columns.
struct HeldFlip {
    int slot = -1;
    double value = 0.0;
    bool in_rhs = true;
    std::vector<double> tau;
    std::vector<double> moves;
    // How far to trust when this switch turns against another that turns within a rounding error of
    // it: 2 where arithmetic may have rounded its time (a wave's, a period of 0.1), 1 where a
    // counter clock times it, 0 where its time is exact. Given only to a run with an event that
    // reads the state.
    int rounding = 0;
};

// One scheduled crossing of an event trigger at an instant (issue #2056).
struct HeldEventStop {
    int event_idx = -1;       // 0-based index into NetworkModel::events()
    bool touch = false;       // true for == or tangent touch (e.g. sin >= 1)
    bool strict = false;      // true when a strict inequality (>, <) crosses here
    bool reads_state = false; // true if the event trigger also reads non-clock state
    bool fires_after = false; // for time/clock-only triggers: probed truth at t*+ (or t* if touch)
    std::vector<double> tau; // ∂t*/∂θ per sensitivity column (empty if none / all 0; NaN at kink)
    bool moved_from_crossing =
        false;          // true when a strict trigger fire was moved 1 ulp past its crossing (#2376)
    bool stays = false; // whether the trigger turns only after this crossing, and not on it (#2386)
    // Whether a counter clock comes to its threshold here, and the trigger holds from there on what
    // `fires_after` says (`T >= 2`); and whether it does so a double before, and the trigger holds
    // it only from here on (`T > 2`). The clock's rounding can put either on the wrong side of a
    // row (Loop::take_timers_at_the_row, Loop::leave_timers_past_the_row).
    bool on_timer = false;
    bool past_timer = false;
    // The trigger is an equality of the time alone, which no double near here satisfies
    // (`time - 1 == 1.3`): the event could never fire, and the run is refused (#2060).
    bool never_holds = false;
    bool to_come = false; // set by the run, where it reads the trigger a rounding error before
};

// Where a plan's moving counter clocks stand (contract D7): clock species[k] at
// start[k] at time t_start, from where it moves at rates[k], until an event
// moves it. Empty in a model with no moving clock.
struct HeldClocks {
    double t_start = 0.0;
    std::vector<int> species;
    std::vector<double> start;
    std::vector<double> rates;

    // Where clock k stands at t: x_i(t_start) + r_i·(t − t_start), rounded as
    // the plan rounds it (_held_plan._clock_at), one multiply and one add.
    double at(std::size_t k, double t) const { return start[k] + rates[k] * (t - t_start); }
};

// Everything that happens at one instant (contract G7): its time, its switch
// flips, and any scheduled event trigger crossings, applied as one batch.
//
// `lands_clocks`: it sets a slot the system reads. A moving clock (HeldClocks)
// can be integrated to a rounding error to either side of where the plan has it
// there, and a power of the clock's distance from a pulse's edge is not defined
// there, or is far from its value on the edge. So the run moves each clock
// within the reach of one instant to where the plan has it.
struct HeldInstant {
    double t = 0.0;
    std::vector<HeldFlip> flips;
    bool lands_clocks = false;
    std::vector<HeldEventStop> event_stops;
    // The value a row on this instant reads of each slot that holds its value
    // before the crossing at the crossing itself (`time <= 2`, `time > 2` at
    // 2), where `flips` gives the value past it: the run reads it for the row
    // alone (issue #2056).
    std::vector<HeldFlip> row_flips;
};

// How a rooted switch's surfaces are placed over its residual u (issue #2055,
// from #1922's switch table).
enum class HeldSurfaceKind : std::uint8_t {
    Zero,         // single surface g = 0
    Floor,        // floor(u): cell [k, k+1)
    Ceil,         // ceil(u): cell (k-1, k]
    Trunc,        // trunc(u), frac(u), mod(a, m): continuous at 0; (-1, 1) for 0
    HalfIntegers, // round(u), rint(u), roundn(u, n): cells (k-0.5, k+0.5)
    Knots,        // table(u): cells split by sorted knots
};

// How a single-surface (HeldSurfaceKind::Zero) switch behaves at g = 0.
enum class HeldHolds : std::uint8_t {
    Gt,  // g > 0: 1 where g > 0, 0 at g <= 0 (W at 0 is 0, written_side = -1)
    Ge,  // g >= 0: 1 where g >= 0, 0 at g < 0 (W at 0 is 1, written_side = +1)
    Eq,  // g == 0: 1 at g == 0, else 0
    Ne,  // g != 0 (or truth): 0 at g == 0, else 1
    Sgn, // sgn/sign: -1 for g < 0, 0 at g == 0, +1 for g > 0
};

// One sparse species partial ∂g/∂x_j of a rooted surface, as an ExprTk
// expression on the held copy.
struct HeldPartial {
    int species = -1;
    std::string expr;
};

// One sparse parameter partial ∂g/∂p_c of a rooted surface for sensitivity
// column `column` (0 <= column < n_p), as an ExprTk expression on the held
// copy.
struct HeldParamPartial {
    int column = -1;
    std::string expr;
};

// One switch (branch slot) attached to a rooted surface. Multiple switches
// sharing one surface (e.g. `X > c` in two rate laws, or `B <= 0` and `B >= 0`)
// attach to one HeldRoot and classify together.
struct HeldRootSlot {
    int slot = -1;
    int switch_id = -1;
    bool in_rhs = true;
    bool is_jump = true; // true for jump switches, false for bends (max/min/abs)
    int sign = 1;        // +1 if this switch's g == +surface_g, -1 if -surface_g
    HeldHolds holds = HeldHolds::Gt;
    HeldSurfaceKind surface_kind = HeldSurfaceKind::Zero;
    bool is_rint = false;          // true for rint (ties to even), false for round (away from 0)
    std::string roundn_scale_expr; // non-empty for roundn(u, n): "10^(n)"
    std::vector<double> knots;
    std::vector<int> affects; // species indices whose reactions read this slot
};

// One distinct surface rooted by the integrator (contract G3, D11 (a), D14).
// Single-surface roots take 1 solver root function g(t, x; b); cell-bounded
// roots (Floor, Ceil, Trunc, HalfIntegers, Knots) take 2: (u - lo) and (hi - u).
struct HeldRoot {
    std::string residual_expr; // g(t, x; b) on the held copy
    std::string gt_expr;       // ∂g/∂t on the held copy ("0" if none)
    std::vector<HeldPartial> gx;
    std::vector<HeldParamPartial> gp; // sparse ∂g/∂p_c for sensitivity columns
    HeldSurfaceKind surface_kind = HeldSurfaceKind::Zero;
    std::vector<double> knots; // sorted knots for Knots (may include step duplicates)
    std::vector<HeldRootSlot> slots;
    // The slots of other switches the residual reads, through functions,
    // derived parameters and other slots too: where one of them flips, the
    // residual can jump, and its own slots are read again (contract G7).
    std::vector<int> reads_slots;
    bool reads_state = true; // false for D11 (a) root_on_t time switches
    bool has_jump = true;    // whether any slot on this surface jumps the RHS
    // Whether the residual is a sum of species, and every rate that reads a slot goes to 0 with
    // it, as `if(N > 0, b*S*I/N, 0)` does: a run reads the slots a little above 0 (contract D8).
    bool fades = false;
    bool grad_complete = true; // false when symbolic gx/gt needs FD fallback (e.g. rateOf)
    bool gp_complete = true;   // false when symbolic gp needs FD fallback
};

// A slot with no surface of its own whose value is determined by other slots
// (e.g. `truth` of an `if` in nested SBML piecewise). Evaluated in topological
// order after any flip.
struct HeldDependent {
    int slot = -1;
    bool in_rhs = true;
    std::string probe_expr; // ExprTk text on the held copy
};

// D8 refusal metadata so non-finite RHS failures during a step or on a surface
// name the offending switch (`solver.branch_not_finite`).
struct HeldRefusal {
    int switch_id = -1;
    int slot = -1;
    int side = 0; // 0 (slot != 0) or 1 (slot == 0)
    bool on_surface = true;
    HeldHolds holds = HeldHolds::Gt;
    std::string residual_expr; // g(t, x; b) on the held copy
    std::string owner;
    std::string op_text;
};

// One comparison of the state within an event's trigger (issue #2057).
struct HeldComparison {
    std::string text;            // as the held copy's trigger has it
    std::string residual_expr;   // zero on its surface, and above 0 where an inequality holds
    std::string gt_expr;         // the residual's partial by the time ("0" if none)
    std::vector<HeldPartial> gx; // and by the species
    // Whether it holds below its surface, where the residual is less than 0, on it, and above it.
    bool holds_below = false;
    bool holds_on = false;
    bool holds_above = false;
};

// One event whose trigger must be rooted by the integrator and screened by D14
// because it reads non-clock state, a D11 (a) root_on_t switch, or an
// expression the crossing schedule cannot place (issue #2056).
struct HeldEventRoot {
    int event_idx = -1;
    std::string residual_expr;        // signed residual g(t, x; b) (> 0 when true), or ""
    std::string gt_expr;              // ∂g/∂t on the held copy ("0" if none)
    std::vector<HeldPartial> gx;      // sparse ∂g/∂x
    std::vector<HeldParamPartial> gp; // sparse ∂g/∂p for sensitivity columns
    bool has_residual = false; // true => root on residual_expr; false => trigger ? +0.5 : -0.5
    bool reads_state = true;   // false for D11 (a) root_on_t event triggers
    bool grad_complete = true;
    bool gp_complete = true;
    bool is_equality = false; // true for g == 0 state event trigger
    bool has_steps = false;   // whether something within the trigger steps (`floor(X) >= 3`)
    // The trigger's comparisons of the state, and its text before, between and after them: what a
    // run reads whose state is on the surface of one (issues #2056, #2057).
    std::vector<HeldComparison> comparisons;
    std::vector<std::string> around;
};

// Per-event metadata supplied by the crossing schedule (issue #2056).
struct HeldEventMeta {
    // Whether the rest of the plan is worked out again after it fires (_held_roots._moves).
    bool moves_schedule = false;
    bool is_scheduled = false;    // true if all trigger crossings are scheduled (not rooted)
    std::vector<int> moved_slots; // scheduled branch slots that this event's firing moves
    std::vector<int> clocks;      // species its trigger's switches read, through a flag's own too
    std::vector<int> moved_triggers; // events whose triggers' scheduled crossings its firing moves
    // Whether its trigger holds on the threshold of each clock it reads (`T >= 2`), or on none
    // (`T > 2`). Empty where it holds on some, or that is not known.
    std::optional<bool> holds_on_threshold;
    std::vector<int> gives_back; // species it assigns what they hold (`S = S`), or can do
};

// The surface of a jump switch that events read: in a trigger, a delay, a priority or what one
// assigns, written there or in a function it calls.
struct HeldEventRead {
    std::string residual_expr;   // zero on the surface
    std::string gt_expr;         // the residual's partial by the time ("0" if none)
    std::vector<HeldPartial> gx; // and by the species
    int root = -1;               // the surface of the plan's (HeldPlan::roots) it is, or -1
    std::vector<int> events;     // those that read it
    std::vector<int> triggers;   // of these, those whose triggers do
    // While the state rests there, what those triggers are on a side of it changes only where one
    // of these changes sign. Or that is not known, and they are to be read again each time.
    std::vector<std::string> gates;
    bool is_read_again = false;
    // Whether its residual moves with species alone: no instant changes the rest of it.
    bool has_fixed_rest = false;
};

// An event's trigger whose stops the run can place itself after a fire that moves them (issue
// #2477): `time - last > period`, where the event sets `last = time`. It reads the time,
// parameters, and values that only events set. Each of its comparisons crosses once, at a time
// that is a formula of those (bngsim._held_timers finds them).
struct HeldTimer {
    int event_idx = -1;
    std::string trigger;            // 1 where it holds, and 0 elsewhere
    std::vector<std::string> times; // when each comparison crosses
    std::vector<bool> strict;       // whether that comparison is strict
};

// Result of re-evaluating the crossing schedule after an event moves clocks,
// switches, or smooth pulses (contract G2, G7 steps 4 and 7; issue #2056).
//
// It gives the plan of (t_now, t_end] by what changed in it (issue #2435), so a
// run's events cost what they change and not what is left of the plan. The run
// keeps the instants it holds after t_now, less those at the times `gone`, and
// takes those of `instants`, each in place of the one it holds at that time.
// Where `whole`, `instants` are all there is, and it keeps none.
struct HeldRescheduleResult {
    std::vector<HeldFlip> immediate_flips; // new branch values at t_now+ for moved scheduled slots
    bool whole = true;
    std::vector<double> gone;
    std::vector<HeldInstant> instants;
    HeldClocks clocks; // where the moving clocks stand at t_now, for every instant after it
    // Every smooth-pulse stop in (t_now, t_end], or, with `same_stops`, those the run has already.
    std::vector<double> stops;
    bool same_stops = false;
    // What a row at t_now reads of a moved slot whose condition there gives the
    // side before t_now (`time > T` after an event sets T = time), where
    // immediate_flips gives the side after it (HeldInstant::row_flips).
    std::vector<HeldFlip> row_flips;
    // Whether the run may place the plan's timers itself at the fires after this one (HeldTimer).
    bool may_place_timers = false;
    // HeldPlan::start_jumps and start_triggers at t_now, of the switches the events moved.
    std::vector<HeldFlip> start_jumps;
    std::vector<std::vector<double>> start_triggers;
};

// `placed`: the events after whose fires the run has placed the timers itself, since the last
// call with a future.
using HeldRescheduleFn = std::function<HeldRescheduleResult(
    double /*t_now*/, double /*t_end*/, const std::vector<double> & /*state*/,
    const std::vector<double> & /*sensitivities_or_empty*/,
    const std::vector<int> & /*fired_events*/, bool /*with_future*/,
    const std::vector<int> & /*placed*/)>;

// A held run's plan: every slot's value just after the start, the instants in
// (t_start, t_end] in ascending order, the stops at smooth narrow pulses
// (issue #1286), any rooted surfaces (state switches and D11 (a) root_on_t
// time switches, issue #2055), and event trigger roots/metadata (issue #2056).
//
// In a run with columns on a model with counter clocks, the τ of a crossing
// on a clock read the clock's rows of the columns where the run starts:
// `start_species` lists the clocks, and `start_rows` their rows, the row of
// start_species[k] at [k * columns, (k + 1) * columns). The run checks them
// against the columns it seeds before it takes a step. Empty otherwise.
struct HeldPlan {
    std::vector<double> branches;
    // As HeldInstant::row_flips, for the run's first row: a slot whose value
    // at the start differs from `branches`, the side after it (`time > 0` at
    // 0).
    std::vector<HeldFlip> start_row_flips;
    // In a run with columns that begins on a crossing of its switches that some column moves: each
    // slot that crosses there, with the value it has before it does and its τ. `branches` has the
    // value after it.
    std::vector<HeldFlip> start_jumps;
    // In a replan's: the τ of each crossing at its start that turns an event's trigger.
    std::vector<std::vector<double>> start_triggers;
    // Whether the run goes on from the one that left its columns, which has taken what crosses at
    // the start already. It takes start_jumps again only where they are not what they were then.
    bool goes_on = false;
    // Where the run goes on from another, a time by which the crossings that run ended on are over,
    // as a counter clock's rounding has them here again.
    double start_over = -std::numeric_limits<double>::infinity();
    // The time it is worked out to: the run's end, or a little past it, where a counter clock can
    // come to its threshold on the end but for its rounding (_held_engine._past_the_end).
    double t_end = -std::numeric_limits<double>::infinity();
    std::vector<HeldInstant> instants;
    HeldClocks clocks; // where the moving clocks stand at the start
    std::vector<double> stops;
    std::vector<int> start_species;
    std::vector<double> start_rows;
    std::vector<HeldRoot> roots;
    std::vector<HeldDependent> dependents;
    // The slots that each output row reads by their conditions, which the run watches for no
    // crossing of: those only the outputs read, in a plain run of a model with no event and no
    // surface to slide along (#2551).
    // Each comes after those it reads.
    std::vector<HeldDependent> at_rows;
    std::vector<HeldRefusal> refusals;
    // Optional per-species additive term-scale expressions for functional rate
    // laws (e.g. `abs(k1) + abs(k2*X)` for `k1 - k2*X`), complementing
    // NetworkModel::compute_flux_split's cross-reaction gross scale (#2055).
    std::vector<HeldPartial> flow_scales;
    // Event trigger roots, per-event schedule-movement metadata, and dynamic
    // rescheduling callback (issue #2056).
    std::vector<HeldEventRoot> event_roots;
    std::vector<HeldEventMeta> event_meta;
    // Where the state rests on one of these, an event that reads it can be refused (G9).
    std::vector<HeldEventRead> event_reads;
    // The triggers the run can place itself, by event. With `check_timers` it has the replan
    // worked out all the same, and compares the two.
    std::vector<HeldTimer> timers;
    bool check_timers = false;
    // Whether its times are on the run's own clock (onto_own_clock), of a run far from t = 0.
    bool elapsed = false;
    HeldRescheduleFn reschedule_fn;
};

} // namespace bngsim
