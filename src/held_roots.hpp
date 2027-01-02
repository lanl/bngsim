// The held engine's roots (contract D11 (a), G3, G7 to G9): the root functions of a
// run's state switches and event triggers, compiled once per run, and the checks a run
// makes on a surface.

#pragma once

#include "bngsim/held.hpp"
#include "cvode_impl.hpp"
#include "held_engine.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace bngsim {

class HeldComparisons;
struct HeldSolver;
namespace held {
class CrossingSides;

// The tolerances of a run. `each_atol` is by species, empty where one serves for all, and is what
// `tracking` (issue #213) starts from where that is on.
struct Tolerances {
    double rtol = 0.0;
    double atol = 0.0;
    const std::vector<double> &each_atol;
    const AtolTracking &tracking;

    // What the solver's error weight holds a species to at the value `x`.
    double at(std::size_t species, double x) const {
        return tolerance_unit(tracking, rtol, each_atol.empty() ? atol : each_atol[species],
                              species, x);
    }
};
} // namespace held

// ─── The held engine (issues #2052, #2055) ──────────────────────────────────
//
// Compiled rooted surfaces for a held run (state switches, D11 (a) time
// roots, and state/root_on_t event triggers). Lives on the stack of
// Impl::run_held / Impl::run_held_columns; null on unrooted runs.
struct HeldRootRuntime {
    struct RootEntry {
        int residual_id = -1;
        int gt_id = -1;
        std::vector<int> gx_ids;
        std::vector<int> gp_ids;
        std::vector<int> roundn_scale_ids;
        int cvode_offset = 0;
        int n_cvode_slots = 1; // 1 for Zero, 2 for cell-bounded [lo, hi]
        double lo = -std::numeric_limits<double>::infinity();
        double hi = std::numeric_limits<double>::infinity();
        // What the run takes from the residual where it reads it: not 0 on a surface that is read
        // from a little above 0 (held_lift_surfaces).
        double lift = 0.0;
    };
    struct EventRootEntry {
        int event_idx = -1;
        int residual_id = -1; // -1 when using trigger_expr_idx - 0.5
        int gt_id = -1;
        std::vector<int> gx_ids;
        std::vector<int> gp_ids;
        int cvode_slot = -1;
        bool has_residual = false;
        bool is_equality = false;
    };
    struct FlowScaleEntry {
        int species = -1;
        int expr_id = -1;
    };

    const HeldPlan *plan = nullptr;
    std::vector<RootEntry> roots;
    std::vector<EventRootEntry> event_roots;
    std::vector<int> dep_probe_ids;
    std::vector<int> at_row_probe_ids;
    NetworkModel::ReadPlan at_row_reads; // what those read
    std::vector<int> refusal_residual_ids;
    std::vector<FlowScaleEntry> flow_scales;
    std::vector<int> slot_to_surface;
    std::vector<int> slot_to_boundary;
    std::vector<int> slot_to_event_idx; // -1 for switch surface slots; event_idx for event slots
    std::vector<int>
        slot_to_event_root; // -1 for switch slots; index into event_roots for event slots
    std::vector<char> slot_reads_time_alone;
    int n_cvode_roots = 0;
    // What those functions, and the partials of the rooted surfaces, read of the model. Only
    // that is brought up to date where they are read: every step is searched at
    // kHeldScreenPoints points (contract D14), the partials are taken at every output row, and a
    // model may have hundreds of functions neither reads (issue #2477).
    NetworkModel::ReadPlan reads;
    // The species among them, read by name or through an observable. Empty where `reads.full`.
    std::vector<int> read_species;
    const std::vector<double> *branches = nullptr;
    const std::vector<char> *event_dormant = nullptr;
    const std::vector<char> *event_start_hold = nullptr;
    const std::vector<bool> *trigger_was_true = nullptr;
    double start_hold_end = 0.0;
    void *cvode_mem = nullptr;
    // The surfaces the run slides along (issue #2057); null in a run that follows none.
    HeldSlides *slides = nullptr;
    // The comparisons of the events' triggers, and those whose surface the state is on still where
    // it has crossed it (held_crossing_sides.hpp). The second is null in a run with no events.
    HeldComparisons *comparisons = nullptr;
    held::CrossingSides *sides = nullptr;

    // A surface of the plan by the text of its residual, which it has in every run of the model:
    // -1 for none, and none for -1.
    int surface_of(const std::string &text) const {
        for (std::size_t r = 0; r < plan->roots.size(); ++r)
            if (plan->roots[r].residual_expr == text)
                return static_cast<int>(r);
        return -1;
    }
    std::string text_of(int surface) const {
        return surface < 0 ? std::string()
                           : plan->roots[static_cast<std::size_t>(surface)].residual_expr;
    }

    bool sliding() const;
    // Whether trigger_beside_a_surface() has an expression for any event, and whether it has one
    // for a slide.
    bool any_beside_a_surface() const;
    bool any_slid_trigger() const;
    // The expression to read in place of event `ei`'s trigger where the model stands on a surface
    // it compares the state with: the run slides along it, has just left it
    // (held_slid_triggers.hpp) or has just crossed it. -1 for the trigger as written.
    int trigger_beside_a_surface(int ei) const;

    void sync_directions() const {
        if (cvode_mem == nullptr || n_cvode_roots <= 0)
            return;
        std::vector<int> dirs(static_cast<std::size_t>(n_cvode_roots), 0);
        for (int j = 0; j < n_cvode_roots; ++j) {
            const bool neg_bad = is_crossing_root(j, -1.0);
            const bool pos_bad = is_crossing_root(j, +1.0);
            if (pos_bad && !neg_bad)
                dirs[static_cast<std::size_t>(j)] = +1;
            else if (neg_bad && !pos_bad)
                dirs[static_cast<std::size_t>(j)] = -1;
            else
                dirs[static_cast<std::size_t>(j)] = 0;
        }
        CVodeSetRootDirection(cvode_mem, dirs.data());
    }

    // Map a CVODES root slot index j -> (surface index, boundary: 0 / -1 / +1) in O(1).
    void decode_cvode_slot(int j, int &surface, int &boundary) const {
        if (j >= 0 && static_cast<std::size_t>(j) < slot_to_surface.size()) {
            surface = slot_to_surface[static_cast<std::size_t>(j)];
            boundary = slot_to_boundary[static_cast<std::size_t>(j)];
            return;
        }
        surface = -1;
        boundary = 0;
    }

    int decode_event_idx(int j) const {
        if (j >= 0 && static_cast<std::size_t>(j) < slot_to_event_idx.size())
            return slot_to_event_idx[static_cast<std::size_t>(j)];
        return -1;
    }

    // Whether root slot `j` reads no state: a condition on the time whose crossings the
    // planner could not list before the run (contract D11).
    bool reads_time_alone(int j) const {
        return slot_reads_time_alone[static_cast<std::size_t>(j)] != 0;
    }

    // Brings what the root functions read of the model up to date at (t, x), and nothing else,
    // unless one may read a rate or a table.
    void refresh(NetworkModel &model, double t, const double *x) const {
        refresh(model, t, x, reads);
    }
    static void refresh(NetworkModel &model, double t, const double *x,
                        const NetworkModel::ReadPlan &reads) {
        if (!reads.full) {
            model.evaluate_read_plan(t, x, reads, /*with_deferred=*/false);
            return;
        }
        model.set_current_time(t);
        model.update_observables(x);
        if (model.uses_rateof())
            model.refresh_rateof_derivs(t, x);
        model.evaluate_functions(t, /*with_deferred=*/false);
    }

    // Evaluates all CVODES root values at (t, x) into `gout` (length n_cvode_roots).
    void eval_all_cvode(NetworkModel &model, double t, const double *x, double *gout) const {
        if (!event_roots.empty()) {
            auto &sp_vec = const_cast<std::vector<Species> &>(model.species());
            const int nsp = model.n_species();
            for (int i = 0; i < nsp; ++i)
                sp_vec[static_cast<std::size_t>(i)].concentration = x[i];
        }
        refresh(model, t, x);
        read_all(model, t, gout);
        if (sliding())
            read_slides(t, x, gout);
    }
    void read_slides(double t, const double *x, double *gout) const;

    // The same from `x` good only for `read_species`. Not where `reads.full`.
    void eval_all_from_read_species(NetworkModel &model, double t, const double *x,
                                    double *gout) const {
        auto &species = const_cast<std::vector<Species> &>(model.species());
        for (const int i : reads.species)
            species[static_cast<std::size_t>(i)].concentration = x[i];
        model.evaluate_read_plan(t, x, reads, /*with_deferred=*/false);
        read_all(model, t, gout);
    }

    // What a root function reads where the state is on a pole of it, `1/(Y - 7)` at Y = 7: a number
    // of the same sign, so that the search goes on past it. NaN stays NaN.
    static constexpr double kAtAPole = 1e150;
    static double short_of_infinity(double g) {
        return std::isinf(g) ? std::copysign(kAtAPole, g) : g;
    }

    // The root functions' values with what they read up to date at `t`.
    void read_all(NetworkModel &model, double t, double *gout) const {
        auto &eval = model.evaluator();
        for (std::size_t r = 0; r < roots.size(); ++r) {
            const RootEntry &re = roots[r];
            const double u = short_of_infinity(eval.evaluate(re.residual_id) - re.lift);
            if (re.n_cvode_slots == 1) {
                gout[re.cvode_offset] = u;
            } else {
                gout[re.cvode_offset] = std::isfinite(re.lo) ? (u - re.lo) : 1.0;
                gout[re.cvode_offset + 1] = std::isfinite(re.hi) ? (re.hi - u) : 1.0;
            }
        }
        // Every step reads these at several points, and most are a residual, read here with no
        // call.
        const bool slid = any_slid_trigger();
        for (const EventRootEntry &er : event_roots)
            gout[er.cvode_slot] =
                short_of_infinity(!slid && is_its_residual(er) ? eval.evaluate(er.residual_id)
                                                               : event_value(er, model, t));
        if (!slid && any_beside_a_surface())
            keep_on_sides(model, gout);
    }

    bool is_dormant(int event) const {
        return event_dormant != nullptr && event >= 0 &&
               static_cast<std::size_t>(event) < event_dormant->size() &&
               (*event_dormant)[static_cast<std::size_t>(event)] != 0;
    }
    bool is_held_at_the_start(int event) const {
        return event_start_hold != nullptr && event >= 0 &&
               static_cast<std::size_t>(event) < event_start_hold->size() &&
               (*event_start_hold)[static_cast<std::size_t>(event)] != 0;
    }
    // Whether the root function of an event is its residual, but where a side is kept of it.
    bool is_its_residual(const EventRootEntry &er) const {
        return er.residual_id >= 0 && !is_dormant(er.event_idx) &&
               !is_held_at_the_start(er.event_idx);
    }
    double event_value(const EventRootEntry &er, NetworkModel &model, double t) const;
    // Moves the residuals in `gout`, read as they stand, to the sides kept of their triggers.
    void keep_on_sides(NetworkModel &model, double *gout) const;

    bool slid_along(int surface) const;

    // Whether CVODES root slot `j` holding value `g_val` is strictly on the
    // wrong side of the currently held branch slots (or event trigger baseline),
    // used to detect a parked switch or parked-at-0 event leaving g == 0.
    bool is_wrong_side(int j, double g_val) const {
        if (!std::isfinite(g_val) || g_val == 0.0)
            return false;
        const int ei = decode_event_idx(j);
        if (ei >= 0) {
            if (event_dormant != nullptr && static_cast<std::size_t>(ei) < event_dormant->size() &&
                (*event_dormant)[static_cast<std::size_t>(ei)] != 0) {
                return false;
            }
            const int eri = slot_to_event_root[static_cast<std::size_t>(j)];
            const bool is_eq = eri >= 0 && event_roots[static_cast<std::size_t>(eri)].is_equality;
            const bool was_true = trigger_was_true != nullptr &&
                                  static_cast<std::size_t>(ei) < trigger_was_true->size() &&
                                  (*trigger_was_true)[static_cast<std::size_t>(ei)];
            if (is_eq)
                return was_true; // parked on equality: leaving 0 in either direction falls
            return was_true ? (g_val < 0.0) : (g_val > 0.0);
        }
        if (branches == nullptr)
            return false;
        int r = -1;
        int boundary = 0;
        decode_cvode_slot(j, r, boundary);
        if (r < 0)
            return false;
        if (slid_along(r))
            return g_val < 0.0; // its slide has ended (HeldSlides::root_functions)
        const HeldRoot &root = plan->roots[static_cast<std::size_t>(r)];
        if (root.surface_kind != HeldSurfaceKind::Zero) {
            // For cell-bounded roots, g_lo = u - lo and g_hi = hi - u are >= 0 inside the cell.
            return g_val < 0.0;
        }
        for (const HeldRootSlot &sl : root.slots) {
            const double cur = (*branches)[static_cast<std::size_t>(sl.slot)];
            const double us = static_cast<double>(sl.sign) * g_val;
            double want = 0.0;
            switch (sl.holds) {
            case HeldHolds::Gt:
                want = us > 0.0 ? 1.0 : 0.0;
                break;
            case HeldHolds::Ge:
                want = us >= 0.0 ? 1.0 : 0.0;
                break;
            case HeldHolds::Eq:
                want = us == 0.0 ? 1.0 : 0.0;
                break;
            case HeldHolds::Ne:
                want = us != 0.0 ? 1.0 : 0.0;
                break;
            case HeldHolds::Sgn:
                want = us > 0.0 ? 1.0 : (us < 0.0 ? -1.0 : 0.0);
                break;
            }
            if (want != cur)
                return true;
        }
        return false;
    }

    // Whether a step that went from the root values `from` to `to` carried any
    // switch surface further across, to the side that contradicts the branch
    // held. A state too large for the step to move it stays where it was, and so does one that is
    // on the surface to rounding at both ends (`stands_on`, of a root slot).
    template <class StandsOn>
    bool goes_on_across(const std::vector<double> &from, const std::vector<double> &to,
                        StandsOn stands_on) const {
        for (int j = 0; j < n_cvode_roots; ++j) {
            const auto uj = static_cast<std::size_t>(j);
            if (decode_event_idx(j) < 0 && is_wrong_side(j, to[uj]) &&
                !(is_wrong_side(j, from[uj]) && std::fabs(to[uj]) <= std::fabs(from[uj])) &&
                !stands_on(j))
                return true;
        }
        return false;
    }

    // Whether a sign-changing crossing of root slot `j` in direction `dir`
    // (+1: neg->pos, -1: pos->neg) leaves or visits a different branch value
    // (or fires/re-arms an event trigger).
    bool is_crossing_root(int j, double dir) const {
        if (!std::isfinite(dir) || dir == 0.0)
            return false;
        const int ei = decode_event_idx(j);
        if (ei >= 0) {
            if (event_dormant != nullptr && static_cast<std::size_t>(ei) < event_dormant->size() &&
                (*event_dormant)[static_cast<std::size_t>(ei)] != 0) {
                return false;
            }
            const int eri = slot_to_event_root[static_cast<std::size_t>(j)];
            const bool is_eq = eri >= 0 && event_roots[static_cast<std::size_t>(eri)].is_equality;
            if (is_eq)
                return true;
            const bool was_true = trigger_was_true != nullptr &&
                                  static_cast<std::size_t>(ei) < trigger_was_true->size() &&
                                  (*trigger_was_true)[static_cast<std::size_t>(ei)];
            return was_true ? (dir < 0.0) : (dir > 0.0);
        }
        if (is_wrong_side(j, dir))
            return true;
        if (branches == nullptr)
            return false;
        int r = -1;
        int boundary = 0;
        decode_cvode_slot(j, r, boundary);
        if (r < 0 || slid_along(r))
            return false;
        const HeldRoot &root = plan->roots[static_cast<std::size_t>(r)];
        if (root.surface_kind != HeldSurfaceKind::Zero)
            return false;
        for (const HeldRootSlot &sl : root.slots) {
            const double cur = (*branches)[static_cast<std::size_t>(sl.slot)];
            if ((sl.holds == HeldHolds::Eq && cur == 0.0) ||
                (sl.holds == HeldHolds::Ne && cur != 0.0)) {
                return true;
            }
        }
        return false;
    }

    // Updates active [lo, hi] cell bounds for cell-bounded roots from `branches`.
    void sync_cells(NetworkModel &model, double t, const double *x) {
        if (branches == nullptr)
            return;
        bool synced = false;
        for (std::size_t r = 0; r < roots.size(); ++r) {
            const HeldRoot &root = plan->roots[r];
            RootEntry &re = roots[r];
            if (root.surface_kind == HeldSurfaceKind::Zero || root.slots.empty())
                continue;
            const double slot_val = (*branches)[static_cast<std::size_t>(root.slots[0].slot)];
            re.lo = -std::numeric_limits<double>::infinity();
            re.hi = std::numeric_limits<double>::infinity();
            if (!std::isfinite(slot_val))
                continue;
            switch (root.surface_kind) {
            case HeldSurfaceKind::Zero:
                break;
            case HeldSurfaceKind::Floor:
                re.lo = slot_val;
                re.hi = slot_val + 1.0;
                break;
            case HeldSurfaceKind::Ceil:
                re.lo = slot_val - 1.0;
                re.hi = slot_val;
                break;
            case HeldSurfaceKind::Trunc:
                if (slot_val == 0.0) {
                    re.lo = -1.0;
                    re.hi = 1.0;
                } else if (slot_val > 0.0) {
                    re.lo = slot_val;
                    re.hi = slot_val + 1.0;
                } else {
                    re.lo = slot_val - 1.0;
                    re.hi = slot_val;
                }
                break;
            case HeldSurfaceKind::HalfIntegers: {
                double scale = 1.0;
                if (!re.roundn_scale_ids.empty() && re.roundn_scale_ids[0] >= 0) {
                    if (!synced) {
                        model.set_current_time(t);
                        model.update_observables(x);
                        model.evaluate_functions(t);
                        synced = true;
                    }
                    scale = model.evaluator().evaluate(re.roundn_scale_ids[0]);
                }
                const double k = std::round(slot_val * scale);
                re.lo = k - 0.5;
                re.hi = k + 0.5;
                break;
            }
            case HeldSurfaceKind::Knots: {
                const int idx = static_cast<int>(std::llround(slot_val));
                const int m = static_cast<int>(root.knots.size());
                if (idx > 0 && idx <= m)
                    re.lo = root.knots[static_cast<std::size_t>(idx - 1)];
                if (idx >= 0 && idx < m)
                    re.hi = root.knots[static_cast<std::size_t>(idx)];
                break;
            }
            }
        }
        sync_directions();
    }
};

// Defined, and described, in src/held_roots.cpp.
#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif
void set_held_branches(NetworkModel &model, std::vector<double> &branches,
                       const std::vector<HeldFlip> &flips);
double held_branch(const std::vector<double> &branches, int slot);
void require_finite_on_branches(NetworkModel &model, const std::vector<HeldFlip> *flipped, double t,
                                const double *x, const double *f, const double *fs,
                                const std::vector<std::string> &columns, bool leaving = false);
int cvode_held_root_fn(sunrealtype t, N_Vector y, sunrealtype *gout, void *user_data);
void maybe_refuse_d8_branch(NetworkModel &model, const HeldRootRuntime *rt,
                            const std::vector<double> &branches, double t, const double *x);
void check_departing_instant_d8(NetworkModel &model, const HeldRootRuntime *rt,
                                const std::vector<double> &branches, double t, const double *x,
                                const HeldInstant &instant, const HeldClocks *clocks);
// From here on reads the switches of each surface that `fades` (HeldRoot) from a few times the
// absolute tolerances above 0, once the residual has been well above that. All that it adds up is
// the solver's error below it, of either sign, and `S*I/(S + I)` there is as large as rounding
// makes it. A run that begins small is of a model in small units, and is read at 0 until it has
// grown.
void held_lift_surfaces(const HeldSolver &solver, HeldRootRuntime *roots, double t,
                        const double *x);

double held_eval_root(NetworkModel &model, const HeldRootRuntime *roots, int r, double t,
                      const double *x);
void held_eval_roots(NetworkModel &model, const HeldRootRuntime *roots, double t, const double *x,
                     std::vector<double> &u);
// `evaluated`: the call before this one read another surface at the same (t, x), so that the
// model's functions need no second look.
void held_eval_root_grad(NetworkModel &model, const HeldRootRuntime *roots, int r, double t,
                         const double *x, std::vector<int> &species, std::vector<double> &gx,
                         double &gt, bool evaluated = false);
double held_eval_roundn_scale(NetworkModel &model, const HeldRootRuntime *roots, int r,
                              int slot_idx, double t, const double *x);
bool held_update_dependents(NetworkModel &model, const HeldRootRuntime *roots,
                            std::vector<double> &branches, double t, const double *x,
                            bool &rhs_changed);
// Sets the slots of HeldPlan::at_rows as their conditions give them at (t, x): whether any changed.
bool held_read_at_row(NetworkModel &model, const HeldRootRuntime *roots,
                      std::vector<double> &branches, double t, const double *x);
void held_check_departing_refusals(NetworkModel &model, const HeldRootRuntime *roots,
                                   const std::vector<double> &branches, double t, const double *x,
                                   const std::vector<RootHit> &hits);
int held_branch_side(const HeldRoot &root, const std::vector<double> &branches);
bool held_side_is_settled(int side, double speed_own, double speed_far, double speed_t, double band,
                          double horizon);
void held_check_rest(const HeldSolver &solver, const HeldRootRuntime *roots,
                     std::vector<double> &branches, std::vector<char> &rest_arrived, double t,
                     double t_prev, double t_end, const double *x, bool from_root,
                     const std::vector<RootHit> &hits);
[[noreturn]] void held_throw_slide(double t, const std::vector<int> &slots);
// "branch slot 1, branch slot 4": the switches a refusal names, which Python then names as written.
std::string held_slots_text(const std::vector<int> &slots);

[[noreturn]] void held_throw_slide_not_unique(double t, const std::vector<int> &slots,
                                              const std::string &what);
[[noreturn]] void held_refuse_columns_on_a_slide(double t, const std::vector<int> &slots);
[[noreturn]] void held_throw_branch_not_unique(double t, const std::vector<int> &slots);
// The solver's tolerance band on a residual whose partials in the state are `gx`.
double held_state_tol_g(const held::Tolerances &tol, const double *x,
                        const std::vector<int> &species, const std::vector<double> &gx);
// How far from its surface a residual can be and be on it to rounding (kHeldOnToRounding), from its
// gradient in the species and `others`, the size of the terms that read none of them.
double held_rounding_g(const double *x, const std::vector<int> &species,
                       const std::vector<double> &gx, double others);

double held_root_tol_g(const HeldRoot &root, const held::Tolerances &tol, const double *x,
                       const std::vector<int> &species, const std::vector<double> &gx);
double held_first_step_target(void *cvode_mem, NetworkModel &model, N_Vector y, double target,
                              double horizon, double rtol, double atol,
                              const std::vector<double> &atol_v, const SolverClock &clock);
#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim
