// bngsim/src/held_engine.hpp — the held engine's run loop
//
// Issue #2052, phase 3.5 of the integrator refactor (#1781), extended by issue
// #2055 (phase 3.8) for state switches and D11 (a) time roots. The loop of a
// run on the held copy of a model (issue #2051): it integrates between the
// instants of its plan and located roots, stops at each, classifies surfaces
// by G9, flips the branch slots there and restarts. It is written against the
// Integrator interface and the Host below alone; docs/development/held-engine.md
// says what it owes, by the contract's numbers
// (docs/development/integrator-contract.md).

#pragma once

#include "bngsim/held.hpp"
#include "crossing_record.hpp"
#include "integrator.hpp"

#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

namespace bngsim::held {

// ── New engine constants (docs/development/tolerance-table.md) ──────────────

// D14: number of evenly spaced interior points per CVODES step at which every
// root is screened on the interpolant to catch a pair of crossings inside one
// step (measured in #2071: 15 finds all 10 windows of band_window at every rtol).
inline constexpr int kHeldScreenPoints = 15;

// D11, D14 (#2057): the roots that read the time alone are read ahead of the run at places no
// farther apart than a kHeldClockRunCells-th of it, and a part between two of them at
// kHeldClockParts more, and so on, where it bends by more than 1/kHeldClockMargin of what would
// take it to zero and back (held_clock_search.hpp). One search makes about kHeldClockMostReadings
// more readings at the most.
inline constexpr std::size_t kHeldClockRunCells = 4096;
inline constexpr std::size_t kHeldClockParts = 8;
inline constexpr double kHeldClockMargin = 64.0;
inline constexpr std::size_t kHeldClockMostReadings = 65536;

// D14: golden-section steps refining a local minimum of |g| toward 0 between
// adjacent interior screen points (0.618^24 ~ 1e-5 of the subinterval),
// catching narrow parabolic windows such as graze_close.
inline constexpr int kHeldScreenGolden = 24;

// G3, G7, D14: root-location bracket width in unit roundoffs of (|t| + |h|),
// matching CVODES's own cv_ttol = 100 * uround * (|t| + |h|) in cvodes.c.
inline constexpr double kHeldRootTolUlps = 100.0;

// G3: the most a crossing may change the flows by, over the whole step it is inside of, for the run
// to go on past it with no restart, as a part of each species' tolerance. The solver's history
// keeps the bend, and steps that grow soon after it make it larger, with no bound that we know.
// What this bar costs is measured: about 0.001 of a tolerance at the most in 16,600 random models.
inline constexpr double kHeldNoRestart = 1e-10;

// D14: a root crossed again and again is read more often than at kHeldScreenPoints points on a step
// that is long beside the time between its crossings: at kHeldPointsPerCrossing for each one to be
// expected, and at kHeldMostScreenPoints at the most.
inline constexpr int kHeldPointsPerCrossing = 8;
inline constexpr int kHeldMostScreenPoints = 1000;

// G3, D14: a root crossed more often than this on one step restarts the run at the next crossing,
// whatever that changes, or the steps would go on growing past any number of crossings. (The
// polynomial of a step is of order 5 at the most: a root linear in the state has no more.)
inline constexpr int kHeldCrossingsPassed = 5;

// G9 (#1548): number of tolerance bands within which a state at rest on both
// sides of a jumping surface is refused as come to rest, matching the
// previous engine's kStateSwitchResolveMargin's 4·√N bands.
inline constexpr double kHeldRestBand = 4.0;

// From 1 to 2, and another for each species `i`: moved by a step times this, no two of them move
// alike.
inline double part_of_its_own(std::size_t i) {
    const double turns = static_cast<double>(i + 1) * 0.6180339887498949; // the golden ratio's
    return 1.0 + (turns - std::floor(turns));
}

// G9 (#2058): a state is on a surface to rounding where the surface's residual is within this
// part of the terms it is the difference of. Which side it is on there says nothing.
inline constexpr double kHeldOnToRounding = 16.0 * std::numeric_limits<double>::epsilon();

// G8 (#2057): how far a step may leave a surface slid along, as a part of the tolerance on its
// residual, before the state is put back on it.
inline constexpr double kHeldSlideBand = 1e-3;

// G8 (#2057): the least part of a rate that counts as read off the joint branch of two slides,
// where bngsim refuses the run: far over the rounding of the rate's terms.
inline constexpr double kHeldJointBand = 1e-9;
// With up to this many slides at once, a joint branch is looked for with every set of two or more
// of them above their surfaces: `A >= 1 && B >= 1 && C < 1 && D < 1` is one such set. With more,
// every two, all, and all but one are.
inline constexpr std::size_t kHeldJointEvery = 5;

// G10, D6 (#2057): K. This many crossings of one switch in a row, each too close to the one before
// to tell the two apart, and the run is refused (solver.chattering).
inline constexpr int kHeldChatterCrossings = 1000;

// G10, D6 (#2057): the floor. Two crossings less than this part of the run apart are too close:
// evenly spread, ten billion of them would fill it. Two on the state are too close as well where it
// went no further from the surface between them than its tolerance.
inline constexpr double kHeldChatterSpan = 1e-10;

// G10, D6 (#2057): a switch whose last kHeldClosingGaps gaps were each at most kHeldClosingRatio of
// the one before closes in on an instant. Asked only where the run is refused for what it meets
// there, to give the reason: such gaps can stop shrinking.
inline constexpr double kHeldClosingRatio = 0.9;
inline constexpr int kHeldClosingGaps = 3;

// G7, D15: order-tie band multiplier on a state crossing's location
// uncertainty σ_t = tol_g / |ġ⁻|. When a state crossing falls within
// kHeldOrderBand·σ_t of a scheduled instant or another coupled state crossing,
// columns whose value depends on the order of the two crossings are refused
// (contract D15); columns unaffected by the order still return.
inline constexpr double kHeldOrderBand = 50.0;

// How far from the fire, from the run's end and from every other stop a trigger the run places
// itself has to cross (HeldTimer, #2477), as a part of the larger of the two times and of 1: well
// past the 64 ulps of one instant, inside which what turns first is the plan's to tell.
inline constexpr double kHeldTimerApart = 1e-12;

// How far from a row, as a part of its time and of 1, a crossing of a counter clock is looked at to
// see whether the clock's rounding alone has it there and not on the row (Host::trigger_turns_on,
// which tells): past what the steps of a long run come to, 5e-11 for 1e5 of them
// (Triggers::clock_reach).
inline constexpr double kHeldTimerNearRow = 1e-9;

// One stop of a trigger the run places itself (Host::timer_stops).
struct TimerStop {
    double t = 0.0;
    HeldEventStop stop;
};

// Result of evaluating a rooted event trigger's implicit crossing speed τ
// (contract G5, sensitivity-terms.md §3, issue #2056).
struct HeldEventRootTau {
    std::vector<double> tau; // length nc (NaN for moving column on grazing)
    bool grazing = false;
    bool reads_state = true;
    double sigma_t = 0.0; // D15 location uncertainty tol_g / |gdot|
    // How long the state takes to the surface, or took from it, at that speed.
    double away = std::numeric_limits<double>::infinity();
    bool searched = false; // whether `tau` came from a search (TurnSearch), and so is rounded
};

// One executed immediate event fire recorded during G7 step 3 for G7 step 6's
// sensitivity jump (crossing::batch_jump, issue #2056).
struct HeldEventFireInfo {
    int event_idx = -1;
    bool from_trigger_time = true;
    std::optional<std::size_t>
        armed_by; // index into fire_records of arming fire (empty if initial)
    std::optional<std::size_t> read_after; // index of the last fire before its values were read
                                           // at its trigger (empty if none; armed_by, or a later
                                           // one where they waited on a compartment's size jump)
    std::optional<double> priority;
    std::vector<double> x_at_read; // state read by this fire's assignments
    std::vector<double> b_at_read; // branch vector read by this fire's assignments
    std::vector<double> values;    // written values parallel to ev.assignments
    bool is_cascade = false;       // true if armed by an earlier fire in this batch
};

// What crosses at an instant, for a refusal to name: events, and branch slots.
struct Crossers {
    std::vector<int> events;
    std::vector<int> slots;
};

// What the loop asks of a run that carries columns, beyond Host (Host::columns).
class ColumnsHost {
  public:
    virtual ~ColumnsHost() = default;

    // Refuses the run's columns at the instant `t` that have no derivative
    // there (contract D12, owed): `at_a_tie`, those the order of the instant's
    // crossings decides, which their τ order differently; `no_tau`, those whose
    // τ is not finite. `there` is what crosses.
    [[noreturn]] virtual void refuse_columns(double t, const std::vector<int> &at_a_tie,
                                             const std::vector<int> &no_tau,
                                             const Crossers &there) = 0;

    // Notes that `columns` have one slope at the instant `t` for their parameter increasing and
    // another for it decreasing, and carry the first from there on (contract D20).
    virtual void note_one_sided(double t, const std::vector<int> &columns) = 0;

    // Refuses the columns `s` that take the state `x` off a corner of the right-hand side that
    // has no switch, on which it has rested up to `t` (contract G9, D12): hypot(u, v) where u
    // and v are both 0 (issue #2538). `ran` is how long the run has been, and so the most it can
    // have rested.
    virtual void refuse_columns_off_corners(double t, double ran, const double *x,
                                            const double *s) = 0;

    // ── Rooted surfaces (issue #2055) ───────────────────────────────────────

    // Evaluates ∂g/∂p of rooted surface `r` at (t, x; b) into `gp` (length nc;
    // parameter columns in [0, n_p), 0.0 for IC columns in [n_p, nc)).
    virtual void eval_root_gp(int r, double t, const double *x, std::vector<double> &gp) = 0;

    // The ODE solver's WRMS tolerance band tol_g on surface `r`'s residual at
    // `x`, whose partials there are `gx`, used for D15 order-tie bands and
    // grazing sensitivity checks: 0.0 for a surface that reads time alone.
    virtual double root_tol_g(int r, const double *x, const std::vector<int> &species,
                              const std::vector<double> &gx) const = 0;

    // For a jumping surface `r` parked at t = t_start (g == 0 and gdot == 0),
    // reports which columns move gdot off 0 on the chosen branch (contract G9:
    // border of G9 kinds, such as a = 0 on park_o or b = 0 on park_w/d13).
    virtual void eval_gdot_column_moves(int r, double t, const double *x, const double *s,
                                        std::vector<int> &moving_cols) = 0;

    // Checks whether any column moving a located root crossing at `t` with
    // speed `tau` requires a comoving frame that has no emitted case.
    virtual void check_root_comoving(double t, const std::vector<double> &tau) = 0;

    // ── Events (issue #2056) ────────────────────────────────────────────────

    // Evaluates implicit crossing speed τ_j = -(g_p[j] + g_x·s⁻_j) / (g_x·f⁻ + g_t)
    // for a located rooted event hit (contract G5, issue #2056 Part 2).
    virtual HeldEventRootTau eval_event_root_tau(int event_idx, double t, double t_span,
                                                 const double *x, const double *s,
                                                 const std::vector<double> &f_before,
                                                 const std::vector<double> &f_scale,
                                                 const std::vector<std::size_t> &f_terms) = 0;

    // Differentiates one executed event fire's assignments into a crossing::Fire
    // (h_x, h_p, h_t) for crossing::batch_jump (contract G5, sensitivity-terms.md §3).
    // `assigned_before` are the species an earlier fire of the batch assigned, and
    // `species_moves` those a column moves: a value is refused where it is not smooth
    // in one of them.
    virtual void build_event_fire_jacobian(double t, const HeldEventFireInfo &info,
                                           const std::vector<char> &assigned_before,
                                           const std::vector<char> &species_moves,
                                           bool any_tau_moves, crossing::Fire &out) = 0;

    // Relative tolerance for event-vs-switch order-commutation comparisons
    // when event assignment Jacobians h_x are computed by finite differences
    // (kEventJumpRelTol in docs/development/tolerance-table.md).
    virtual double event_jump_rel_tol() const = 0;

    // Whether the state `x` and its column `s` in `j` are, to within the solver's error, `x_after`
    // and `s_after`.
    virtual bool is_the_same(int j, const std::vector<double> &x,
                             const std::vector<double> &x_after, const double *s,
                             const std::vector<double> &s_after) const = 0;

    // Moves the state `x` and its column `s` in `j` by the solver's error in them, each species by
    // a part of its own.
    virtual void move_by_error(int j, std::vector<double> &x, double *s) const = 0;

    // Evaluates `event_idx`'s assignments at `(t, x_read)` on the currently
    // held branches and writes the assigned species into `x_target` (leaving
    // unassigned species untouched).
    virtual void eval_event_apply(double t, const std::vector<double> &x_read, int event_idx,
                                  std::vector<double> &x_target) = 0;

    // Evaluates the boolean truth of every model event's trigger at `(t, x)`
    // on the currently held branches.
    virtual void eval_event_triggers(double t, const std::vector<double> &x,
                                     std::vector<char> &truths) = 0;

    // Whether what an event writes can move the trigger of one.
    virtual bool events_move_triggers() = 0;

    // The flags of an event that writes nothing else (`species` is -1 for any other): it waits for
    // `species` to cross a level that does not move, and each species it writes gets a constant,
    // from events of that kind alone, the events `writers` lists for it. Nothing reads them but
    // reactions whose rates read no species but that one and its flags, and not the time. With
    // `species` on the level, such a rate is the same for the rest of the run.
    struct Flags {
        int species = -1;
        std::vector<std::vector<int>> writers;
    };
    virtual const Flags &flags_of(int event) = 0;

    // Evaluates `event_idx`'s priority at `(t, x)` on the currently held
    // branches.
    virtual double eval_event_priority(double t, const std::vector<double> &x, int event_idx) = 0;
};

// The surfaces a plain run slides along (contract G8): where the flows on both sides of a switch's
// surface point into it, the state stays on it and moves on the blend of the two that keeps it
// there. While it slides, the integrator's flows are the blend, and the surface's slots hold what
// the condition as written gives on the surface.
class Slides {
  public:
    virtual ~Slides() = default;

    virtual bool any() const = 0;
    virtual bool on(int surface) const = 0;
    // Where the residual of a surface slid along stands.
    virtual double boundary(int surface) const = 0;

    // Slides along `surface` from (t, x), and along every other that is the same surface there.
    // `as_written` gets the values their slots are to take. False where the run cannot.
    virtual bool begin(double t, const double *x, int surface, double boundary,
                       std::vector<HeldFlip> &as_written) = 0;
    // Slides along `surface`, and those with it, no more.
    virtual void end(int surface) = 0;

    // Whether the state at (t, x) is on `surface`, which it slides along, to within the tolerance.
    virtual bool within_tolerance(double t, const double *x, int surface) = 0;
    // The surface whose root is the end of the slide along `surface`.
    virtual int lead(int surface) const = 0;
    // Where that slide has come to its end at (t, x): the side of `surface` whose flow has stopped
    // pointing into it. 0 where neither has.
    virtual int side_left_for(double t, const double *x, int surface) = 0;
    // Whether the slides the run is on hold the state at (t, x), all of them together.
    virtual bool holds(double t, const double *x) = 0;

    // The state goes to `side` of `surface`, whose slide has ended.
    virtual void leaves(int surface, int side) = 0;
    // Puts the state `x`, at `t`, on the side it goes to of each surface whose slide has ended
    // since this was last called, where a rounding, or what a slide may leave it off the surface
    // by, has it on the other. Whether it moved it.
    virtual bool put_on_sides(double t, double *x) = 0;
    // The state has come to `surface` at (t, x), along which the run may have slid before, and its
    // switches are on the side it goes to.
    virtual void comes_to(double t, const double *x, int surface) = 0;
};

// What the loop asks of the run beyond the integrator: the model's slots,
// rooted surfaces, rows, and refusals.
class Host {
  public:
    virtual ~Host() = default;

    // Sets the slots one instant flips.
    virtual void flip(const std::vector<HeldFlip> &flips) = 0;

    // The value slot `slot` holds now.
    virtual double branch(int slot) const = 0;

    // Sets the slots of `flips` for a row, or the events of an instant, to
    // read, and nothing else: no flip of the run's, so no refusal names them
    // (HeldInstant::row_flips).
    virtual void row_branches(const std::vector<HeldFlip> &flips) = 0;

    // Records row `i` at time `t` from the state `x` and the columns `s`
    // (null in a plain run), which it leaves as it found them.
    virtual void row(int i, double t, const double *x, const double *s) = 0;

    // A row or an instant at `t`, reached with no step from `t_now`, where
    // the integrator stands (Integrator::too_close): refused where the model
    // moves past its tolerance over the gap.
    virtual void in_band(double t_now, double t, const double *x) = 0;

    // The right-hand side `f` at (t, x) on the branches just set, and the
    // columns' `fs` where the integrator gave them (else null): refused by
    // name where either is not finite, before the integrator is handed it.
    virtual void require_finite(double t, const double *x, const double *f, const double *fs) = 0;

    // The right-hand side `f` at (t, x) on the branches the instant at `t`
    // leaves, each flipped slot at its value before it (`flips`), which the
    // columns' jump there reads (G5): refused by name where it is not finite.
    virtual void require_finite_before(double t, const double *x, const double *f,
                                       const std::vector<HeldFlip> &flips) = 0;

    // Called once per row and once per stop: the run's time budget.
    virtual void tick() = 0;

    // Whether two values of one counter clock are within one instant of each
    // other, as the plan reads a clock's rounding (#737): how far a clock the
    // run integrated may stand from where the plan has it at an instant and
    // still be moved there (HeldInstant::lands_clocks).
    virtual bool one_instant(double a, double b) const = 0;

    // ── Rooted surfaces (issue #2055) ───────────────────────────────────────

    // Number of rooted surfaces in plan.roots (0 when no state/root_on_t roots).
    virtual int n_roots() const = 0;

    // Evaluates rooted surface `r`'s residual g(t, x; b) (or u for cell-bounded)
    // on the held copy with the current branch slots.
    virtual double eval_root(int r, double t, const double *x) = 0;

    // Evaluates every rooted surface's residual at (t, x; b) into u, reading
    // the model's functions once for all of them.
    virtual void eval_roots(double t, const double *x, std::vector<double> &u) = 0;

    // Evaluates sparse ∂g/∂x and ∂g/∂t of rooted surface `r` at (t, x; b). `evaluated`: the call
    // before this one read another surface, one with `grad_complete`, at the same point.
    virtual void eval_root_grad(int r, double t, const double *x, std::vector<int> &species,
                                std::vector<double> &gx, double &gt, bool evaluated = false) = 0;

    // Evaluates roundn's scale `10^n` for a HalfIntegers slot with a scale
    // expression (returns 1.0 when none).
    virtual double eval_roundn_scale(int r, int slot_idx, double t, const double *x) = 0;

    // Evaluates dependent slots (plan.dependents) in topological order on the
    // held copy, setting any that changed. Returns true if any changed, and
    // sets `rhs_changed` if any in-RHS dependent slot changed.
    virtual bool update_dependents(double t, const double *x, bool &rhs_changed) = 0;

    // Sets the slots only the outputs read (plan.at_rows) as their conditions give them at a row.
    // Returns true if any changed.
    virtual bool read_at_row(double t, const double *x) = 0;

    // Updates active cell bounds [lo, hi] for every cell-bounded root from the
    // current branch slots, so the integrator's root callback tracks the new cells.
    virtual void sync_root_cells(double t, const double *x) = 0;

    // Contract D8: before flipping at a located root, check whether any hit
    // surface has an `on_surface` D8 refusal on the branch currently held.
    virtual void check_departing_refusals(double t, const double *x,
                                          const std::vector<RootHit> &hits) = 0;

    // Contract D8: before flipping at a scheduled instant, check whether any
    // departing branch has an `on_surface` D8 refusal (e.g. `log(X)` as a
    // counter clock X reaches 0). `clocks`: where the plan has the clocks there, null for none.
    virtual void check_departing_instant_refusals(double t, const double *x,
                                                  const HeldInstant &instant,
                                                  const HeldClocks *clocks) = 0;

    // Reads a guard on a sum of species from a little above 0 once it has been well above it,
    // where what it guards goes to 0 with the sum (HeldRoot::fades).
    virtual void lift_surfaces(double, const double *) {}
    // Whether surface `r` is one it reads so. What jumps across it is below the tolerances.
    virtual bool lifted(int) const { return false; }

    // Checks #1548's rest refusal at (t, x) over horizon [t_prev, t_end]:
    // refuses a jump switch whose state came to rest within tolerance of its
    // surface without crossing (contract G9). When `from_root` is true, a root
    // arrived from off-surface onto g == 0 is also checked. `hits` are the crossings the run
    // stands on: one at a pole or a jump of its residual is asked only whether the flow made it.
    virtual void check_rest(double t, double t_prev, double t_end, const double *x, bool from_root,
                            const std::vector<RootHit> &hits) = 0;

    // The run's tolerance on the residual of surface `r` at `x`, whose gradient is `gx` by
    // `species`: 0 where the run has none.
    virtual double root_tolerance(int, const double *, const std::vector<int> &,
                                  const std::vector<double> &) {
        return 0.0;
    }

    // Whether species `i` cannot go below 0: a concentration, and not a variable with a sign.
    virtual bool stays_at_0(int) const { return true; }

    // Whether surfaces `r` and `other` are one at (t, x) (`X > 1`, `2*X < 2`), and whether their
    // residuals rise together (`way` 1) or not (-1).
    virtual bool same_surface(double, const double *, int, int, int &) { return false; }

    // The surfaces the run slides along; null in a run that does not follow one.
    virtual Slides *slides() { return nullptr; }

    // Refuses a crossing whose G9 classification is a slide, where the run does not follow it.
    [[noreturn]] virtual void refuse_slide(double t, const std::vector<int> &slots) = 0;

    // Refuses switches located together whose joint G9 classification has more
    // than one solution (contract D16, `solver.branch_not_unique`).
    [[noreturn]] virtual void refuse_branch_not_unique(double t, const std::vector<int> &slots) = 0;

    // ── Events (issue #2056) ────────────────────────────────────────────────

    // Number of events on the model (0 when the model has none).
    virtual int n_events() const = 0;

    // Initializes event trigger baselines and pending delayed executions at t0
    // (reading EventCarry on continued legs or initialValue on fresh runs).
    // Returns true if any event triggers at t0 or a carried delayed execution is
    // due at t0.
    virtual bool init_events_at_start(double t0, const double *x, std::vector<int> &t0_firing) = 0;

    // Finalizes t0 event setup after any t0 firing batch has settled (runs the
    // #340/#934 start_hold / flat_start check and syncs event root directions).
    virtual void finish_events_at_start(double t0, const double *x, bool t0_fired) = 0;

    // Earliest pending delayed event execution time (+inf if none).
    virtual double next_pending_event_time() const = 0;

    // Tells the events that the run has come to (t, x): a trigger true at one time only falls once
    // it is past, and at an output row an event that sleeps may wake (GH #95).
    virtual void on_event_advance(double t, const double *x, bool at_output) = 0;
    // The same at the end of a step and at an output row, with every event up to there fired:
    // refuses an event that has left the state behind (RepeatGuard::refuse_one_left_behind).
    virtual void on_event_step(double t, const double *x) = 0;

    // Whether event `ei`'s trigger turns at the time `row`, to the rounding of the counter clocks
    // it reads, which run on from (t, x) until then.
    virtual bool trigger_turns_on(int ei, double t, const double *x, double row) = 0;

    // Whether each event's trigger holds at (t, x) on the branches set, for those that read the
    // state; false for the others.
    virtual std::vector<char> read_triggers(double t, const double *x) = 0;

    // Whether each event's trigger held when the run last read it.
    virtual std::vector<char> triggers_held() const = 0;

    // Per event, the side fire_events is not to read its trigger as leaving (1: true, 0: false; -1:
    // it reads what it reads), or empty for none.
    virtual void hold_triggers(std::vector<signed char> sides) = 0;

    // The slots of bends whose surface the state is on, where fire_events reads them as written and
    // the run holds another value: the one the derivative of what an event assigns is taken on.
    virtual void hold_bends(std::vector<HeldFlip>) {}

    // G7 step 3: fires the event batch at `t` (from scheduled event stops,
    // located event-root hits, explicit seed risers, function flips from step 2,
    // or due delayed executions), honoring priority, seeded RNG tie-breaking,
    // UVFTT, delays, persistence, compartment size jumps, #947 strict twins, and
    // D6 chatter/Zeno guards. Invokes `on_after_fire(ei)` after each immediate
    // fire so the loop can re-read state switches and moved scheduled switches
    // (G7 step 4) before cascade checks and !UVFTT reads. Mutates `x` in place
    // and appends fired event indices to `fired_events`.
    // Returns true if any immediate event executed.
    virtual bool fire_events(double t, double *x, const std::vector<HeldEventStop> &scheduled_stops,
                             const std::vector<RootHit> &root_hits,
                             const std::vector<int> &seed_risers, double root_tol, bool on_crossing,
                             const std::function<void(int)> &on_after_fire,
                             std::vector<int> &fired_events,
                             std::vector<HeldEventFireInfo> *fire_records) = 0;

    // Whether event `ei` moves any scheduled clock, switch, or smooth pulse.
    virtual bool event_moves_schedule(int ei) const = 0;

    // G2 / G7 steps 4 & 7: re-evaluates the crossing schedule after moved events
    // fire at `t_now`. `placed`: as HeldRescheduleFn's.
    virtual HeldRescheduleResult reschedule(double t_now, double t_end, const double *x,
                                            const double *s, const std::vector<int> &fired_events,
                                            bool with_future, const std::vector<int> &placed) = 0;

    // Adds to `stops` those of `triggers` in (t_now, t_end] from the state `x`, as the plan places
    // them (HeldTimer). False where that is the plan's to work out: one of them is no timer, or it
    // crosses too close to the start, to the end or to another crossing of its own.
    virtual bool timer_stops(double t_now, double t_end, const double *x,
                             const std::vector<int> &triggers, std::vector<TimerStop> &stops) = 0;

    // The events of an instant are done with, or those of the start, and the run goes on from
    // (t, x): settles the triggers on whose threshold that leaves the state
    // (held_crossing_sides.hpp), and has CVODES look for the turns the triggers now have to come.
    virtual void go_on_from(double t, const double *x) = 0;

    // Clears #1548 rest-arrival tracking for any state surface whose residual
    // was explicitly placed on g == 0 by event `fired_ei` (contract G9).
    virtual void note_event_on_surface(double t, const double *x, int fired_ei) = 0;

    // ── The columns ─────────────────────────────────────────────────────────

    // What only a run with columns is asked. Not to be called in a plain run.
    virtual ColumnsHost &columns() = 0;
};

// What may end a run before its last row: a stop condition, or a steady state (contract G7 step 8,
// D18). Between two of the places the loop asks, the integrator asks along its steps
// (AdvanceOutcome::Stopped).
class Ends {
  public:
    virtual ~Ends() = default;
    // Whether the run ends on row `i`, just recorded at `t`.
    virtual bool on_row(int i, double t) = 0;
    // Whether it ends at `t`, short of the next row, where all that changes at `t` is done and has
    // left the state `x`.
    virtual bool between_rows(double t, const double *x) = 0;
};

// Where a run ended: its last row and the time of that row.
struct RunEnd {
    int row = 0;
    double t = 0.0;
    // The columns before the plan's switches jumped them there: empty where none did. Not known
    // where an event fired there as well, or the state crossed a surface.
    bool knows_jump = false;
    std::vector<double> before_jump;
};

// Runs a held plan over the output times `t_out`, the first at the start,
// from the integrator as it stands there, or until one of `ends` (null: none)
// ends it. Its last row is then where it ended, in place of the row it was on
// its way to. `before_jump` is what the run it goes on from (HeldPlan::goes_on) had for its
// columns before its last jump, those it left where it made none; null where that is not known.
RunEnd run(Integrator &integ, Host &host, const HeldPlan &plan, const std::vector<double> &t_out,
           Ends *ends = nullptr, const std::vector<double> *before_jump = nullptr);

} // namespace bngsim::held
