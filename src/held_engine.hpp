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

#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace bngsim::held {

// ── New engine constants (docs/development/tolerance-table.md) ──────────────

// D14: number of evenly spaced interior points per CVODES step at which every
// root is screened on the interpolant to catch a pair of crossings inside one
// step (measured in #2071: 15 finds all 10 windows of band_window at every rtol).
inline constexpr int kHeldScreenPoints = 15;

// D14: golden-section steps refining a local minimum of |g| toward 0 between
// adjacent interior screen points (0.618^24 ~ 1e-5 of the subinterval),
// catching narrow parabolic windows such as graze_close.
inline constexpr int kHeldScreenGolden = 24;

// G3, G7, D14: root-location bracket width in unit roundoffs of (|t| + |h|),
// matching CVODES's own cv_ttol = 100 * uround * (|t| + |h|) in cvodes.c.
inline constexpr double kHeldRootTolUlps = 100.0;

// G9 (#1548): number of tolerance bands within which a state at rest on both
// sides of a jumping surface is refused as come to rest, matching today's
// kStateSwitchResolveMargin's 4·√N bands.
inline constexpr double kHeldRestBand = 4.0;

// G7, D15: order-tie band multiplier on a state crossing's location
// uncertainty σ_t = tol_g / |ġ⁻|. When a state crossing falls within
// kHeldOrderBand·σ_t of a scheduled instant or another coupled state crossing,
// columns whose value depends on the order of the two crossings are refused
// (contract D15); columns unaffected by the order still return.
inline constexpr double kHeldOrderBand = 50.0;

// Result of evaluating a rooted event trigger's implicit crossing speed τ
// (contract G5, sensitivity-terms.md §3, issue #2056).
struct HeldEventRootTau {
    std::vector<double> tau; // length nc (NaN for moving column on grazing)
    bool grazing = false;
    bool reads_state = true;
    double sigma_t = 0.0; // D15 location uncertainty tol_g / |gdot|
    // How long the state takes to the surface, or took from it, at that speed.
    double away = std::numeric_limits<double>::infinity();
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

    // Refuses the run's columns at the instant `t` that have no derivative
    // there (contract D12, owed): `at_a_tie`, those the order of the instant's
    // crossings decides, which their τ order differently; `no_tau`, those whose
    // τ is not finite.
    [[noreturn]] virtual void refuse_columns(double t, const std::vector<int> &at_a_tie,
                                             const std::vector<int> &no_tau) = 0;

    // Called once per row and once per stop: the run's time budget.
    virtual void tick() = 0;

    // Whether two values of one counter clock are within one instant of each
    // other, as the plan reads a clock's rounding (#737): how far a clock the
    // run integrated may stand from where the plan has it at an instant and
    // still be moved there (HeldInstant::clocks).
    virtual bool one_instant(double a, double b) const = 0;

    // ── Rooted surfaces (issue #2055) ───────────────────────────────────────

    // Number of rooted surfaces in plan.roots (0 when no state/root_on_t roots).
    virtual int n_roots() const { return 0; }

    // Evaluates rooted surface `r`'s residual g(t, x; b) (or u for cell-bounded)
    // on the held copy with the current branch slots.
    virtual double eval_root(int r, double t, const double *x) {
        (void)r;
        (void)t;
        (void)x;
        return 0.0;
    }

    // Evaluates every rooted surface's residual at (t, x; b) into u, reading
    // the model's functions once for all of them.
    virtual void eval_roots(double t, const double *x, std::vector<double> &u) {
        u.resize(static_cast<std::size_t>(n_roots()));
        for (int r = 0; r < n_roots(); ++r)
            u[static_cast<std::size_t>(r)] = eval_root(r, t, x);
    }

    // Evaluates sparse ∂g/∂x and ∂g/∂t of rooted surface `r` at (t, x; b).
    virtual void eval_root_grad(int r, double t, const double *x, std::vector<int> &species,
                                std::vector<double> &gx, double &gt) {
        (void)r;
        (void)t;
        (void)x;
        species.clear();
        gx.clear();
        gt = 0.0;
    }

    // Evaluates ∂g/∂p of rooted surface `r` at (t, x; b) into `gp` (length nc;
    // parameter columns in [0, n_p), 0.0 for IC columns in [n_p, nc)).
    virtual void eval_root_gp(int r, double t, const double *x, std::vector<double> &gp) {
        (void)r;
        (void)t;
        (void)x;
        gp.clear();
    }

    // Returns the ODE solver's WRMS tolerance band tol_g on surface `r`'s
    // residual at (t, x), used for D15 order-tie bands and grazing sensitivity
    // checks. Returns 0.0 for unrooted or time-only roots.
    virtual double root_tol_g(int r, double t, const double *x, const std::vector<int> &species,
                              const std::vector<double> &gx) const {
        (void)r;
        (void)t;
        (void)x;
        (void)species;
        (void)gx;
        return 0.0;
    }

    // For a jumping surface `r` parked at t = t_start (g == 0 and gdot == 0),
    // reports which columns move gdot off 0 on the chosen branch (contract G9:
    // border of G9 kinds, such as a = 0 on park_o or b = 0 on park_w/d13).
    virtual void eval_gdot_column_moves(int r, double t, const double *x, const double *s,
                                        const std::vector<int> &species,
                                        const std::vector<double> &gx, double gt,
                                        std::vector<int> &moving_cols) {
        (void)r;
        (void)t;
        (void)x;
        (void)s;
        (void)species;
        (void)gx;
        (void)gt;
        moving_cols.clear();
    }

    // Checks whether any column moving a located root crossing at `t` with
    // speed `tau` requires a comoving frame that has no emitted case.
    virtual void check_root_comoving(double t, const std::vector<double> &tau) {
        (void)t;
        (void)tau;
    }

    // Evaluates roundn's scale `10^n` for a HalfIntegers slot with a scale
    // expression (returns 1.0 when none).
    virtual double eval_roundn_scale(int r, int slot_idx, double t, const double *x) {
        (void)r;
        (void)slot_idx;
        (void)t;
        (void)x;
        return 1.0;
    }

    // Evaluates dependent slots (plan.dependents) in topological order on the
    // held copy, setting any that changed. Returns true if any changed, and
    // sets `rhs_changed` if any in-RHS dependent slot changed.
    virtual bool update_dependents(double t, const double *x, bool &rhs_changed) {
        (void)t;
        (void)x;
        rhs_changed = false;
        return false;
    }

    // Updates active cell bounds [lo, hi] for every cell-bounded root from the
    // current branch slots, so the integrator's root callback tracks the new cells.
    virtual void sync_root_cells(double t, const double *x) {
        (void)t;
        (void)x;
    }

    // Contract D8: before flipping at a located root, check whether any hit
    // surface has an `on_surface` D8 refusal on the branch currently held.
    virtual void check_departing_refusals(double t, const double *x,
                                          const std::vector<RootHit> &hits) {
        (void)t;
        (void)x;
        (void)hits;
    }

    // Contract D8: before flipping at a scheduled instant, check whether any
    // departing branch has an `on_surface` D8 refusal (e.g. `log(X)` as a
    // counter clock X reaches 0).
    virtual void check_departing_instant_refusals(double t, const double *x,
                                                  const HeldInstant &instant) {
        (void)t;
        (void)x;
        (void)instant;
    }

    // Checks #1548's rest refusal at (t, x) over horizon [t_prev, t_end]:
    // refuses a jump switch whose state came to rest within tolerance of its
    // surface without crossing (contract G9). When `from_root` is true, a root
    // arrived from off-surface onto g == 0 is also checked.
    virtual void check_rest(double t, double t_prev, double t_end, const double *x,
                            bool from_root) {
        (void)t;
        (void)t_prev;
        (void)t_end;
        (void)x;
        (void)from_root;
    }

    // Refuses a crossing whose G9 classification is a slide (until #2057).
    [[noreturn]] virtual void refuse_slide(double t, const std::vector<int> &slots) {
        (void)t;
        (void)slots;
        throw std::logic_error("run_held: slide refusal not implemented by host");
    }

    // Refuses switches located together whose joint G9 classification has more
    // than one solution (contract D16, `solver.branch_not_unique`).
    [[noreturn]] virtual void refuse_branch_not_unique(double t, const std::vector<int> &slots) {
        (void)t;
        (void)slots;
        throw std::logic_error("run_held: branch_not_unique refusal not implemented by host");
    }

    // ── Events (issue #2056) ────────────────────────────────────────────────

    // Number of events on the model (0 when the model has none).
    virtual int n_events() const { return 0; }

    // Initializes event trigger baselines and pending delayed executions at t0
    // (reading EventCarry on continued legs or initialValue on fresh runs).
    // Returns true if any event triggers at t0 or a carried delayed execution is
    // due at t0.
    virtual bool init_events_at_start(double t0, const double *x, std::vector<int> &t0_firing) {
        (void)t0;
        (void)x;
        t0_firing.clear();
        return false;
    }

    // Finalizes t0 event setup after any t0 firing batch has settled (runs the
    // #340/#934 start_hold / flat_start check and syncs event root directions).
    virtual void finish_events_at_start(double t0, const double *x, bool t0_fired) {
        (void)t0;
        (void)x;
        (void)t0_fired;
    }

    // Earliest pending delayed event execution time (+inf if none).
    virtual double next_pending_event_time() const {
        return std::numeric_limits<double>::infinity();
    }

    // Notifies the event runtime after the integrator advanced (t_prev -> t_now)
    // so scheduled touch triggers can record falling edges between stops and
    // dormant clamp events can re-arm at output rows (GH #95).
    virtual void on_event_advance(double t_prev, double t_now, const double *x, bool at_output) {
        (void)t_prev;
        (void)t_now;
        (void)x;
        (void)at_output;
    }

    // Whether each event's trigger holds at (t, x) on the branches set, for those that read the
    // state; false for the others.
    virtual std::vector<char> read_triggers(double t, const double *x) {
        (void)t;
        (void)x;
        return {};
    }

    // Per event, the side fire_events is not to read its trigger as leaving (1: true, 0: false; -1:
    // it reads what it reads), or empty for none.
    virtual void hold_triggers(std::vector<signed char> sides) { (void)sides; }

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
                             std::vector<HeldEventFireInfo> *fire_records = nullptr) {
        (void)t;
        (void)x;
        (void)scheduled_stops;
        (void)root_hits;
        (void)seed_risers;
        (void)root_tol;
        (void)on_crossing;
        (void)on_after_fire;
        fired_events.clear();
        if (fire_records != nullptr)
            fire_records->clear();
        return false;
    }

    // Whether event `ei` moves any scheduled clock, switch, or smooth pulse.
    virtual bool event_moves_schedule(int ei) const {
        (void)ei;
        return false;
    }

    // G2 / G7 steps 4 & 7: re-evaluates the crossing schedule after moved events
    // fire at `t_now`.
    virtual HeldRescheduleResult reschedule(double t_now, double t_end, const double *x,
                                            const double *s, const std::vector<int> &fired_events,
                                            bool with_future) {
        (void)t_now;
        (void)t_end;
        (void)x;
        (void)s;
        (void)fired_events;
        (void)with_future;
        return {};
    }

    // Updates CVODES root directions for event roots after trigger_was_true changes.
    virtual void sync_event_roots() {}

    // Clears #1548 rest-arrival tracking for any state surface whose residual
    // was explicitly placed on g == 0 by event `fired_ei` (contract G9).
    virtual void note_event_on_surface(double t, const double *x, int fired_ei) {
        (void)t;
        (void)x;
        (void)fired_ei;
    }

    // Evaluates implicit crossing speed τ_j = -(g_p[j] + g_x·s⁻_j) / (g_x·f⁻ + g_t)
    // for a located rooted event hit (contract G5, issue #2056 Part 2).
    virtual HeldEventRootTau eval_event_root_tau(int event_idx, double t, double t_span,
                                                 const double *x, const double *s,
                                                 const std::vector<double> &f_before,
                                                 const std::vector<double> &f_scale,
                                                 const std::vector<std::size_t> &f_terms) {
        (void)event_idx;
        (void)t;
        (void)t_span;
        (void)x;
        (void)s;
        (void)f_before;
        (void)f_scale;
        (void)f_terms;
        return {};
    }

    // Differentiates one executed event fire's assignments into a crossing::Fire
    // (h_x, h_p, h_t) for crossing::batch_jump (contract G5, sensitivity-terms.md §3).
    virtual void build_event_fire_jacobian(double t, const HeldEventFireInfo &info,
                                           const std::vector<double> &x_before,
                                           const std::vector<char> &assigned_before,
                                           const std::vector<char> &species_moves,
                                           bool any_tau_moves, crossing::Fire &out) {
        (void)t;
        (void)info;
        (void)x_before;
        (void)assigned_before;
        (void)species_moves;
        (void)any_tau_moves;
        out = {};
    }

    // Relative tolerance for event-vs-switch order-commutation comparisons
    // when event assignment Jacobians h_x are computed by finite differences
    // (reuses kEventJumpRelTol from docs/development/tolerance-table.md).
    virtual double event_jump_rel_tol() const { return 0.0; }

    // Checks whether applying two ordered subsets of primary events in opposite
    // orders from `x_before` leaves the same final state `x` to within rounding
    // (used for D12 multi-event tie value-commutation checks, e.g. event_touch_tie).
    virtual bool eval_event_orders_commute(double t, const std::vector<double> &x_before,
                                           const std::vector<int> &order_a,
                                           const std::vector<int> &order_b) {
        (void)t;
        (void)x_before;
        (void)order_a;
        (void)order_b;
        return false;
    }

    // Evaluates the state after executing the events in `event_indices` from
    // `x_in` on the currently held branches (for switch+event tie order tests).
    virtual void eval_events_map(double t, const std::vector<double> &x_in,
                                 const std::vector<int> &event_indices,
                                 std::vector<double> &x_out) {
        (void)t;
        (void)event_indices;
        x_out = x_in;
    }

    // Evaluates `event_idx`'s assignments at `(t, x_read)` on the currently
    // held branches and writes the assigned species into `x_target` (leaving
    // unassigned species untouched).
    virtual void eval_event_apply(double t, const std::vector<double> &x_read, int event_idx,
                                  std::vector<double> &x_target) {
        (void)t;
        (void)x_read;
        (void)event_idx;
        (void)x_target;
    }

    // Evaluates the boolean truth of every model event's trigger at `(t, x)`
    // on the currently held branches.
    virtual void eval_event_triggers(double t, const std::vector<double> &x,
                                     std::vector<char> &truths) {
        (void)t;
        (void)x;
        truths.clear();
    }

    // Evaluates `event_idx`'s priority at `(t, x)` on the currently held
    // branches.
    virtual double eval_event_priority(double t, const std::vector<double> &x, int event_idx) {
        (void)t;
        (void)x;
        (void)event_idx;
        return 0.0;
    }
};

// Runs a held plan over the output times `t_out`, the first at the start,
// from the integrator as it stands there.
void run(Integrator &integ, Host &host, const HeldPlan &plan, const std::vector<double> &t_out);

} // namespace bngsim::held
