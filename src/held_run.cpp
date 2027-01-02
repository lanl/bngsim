// A run on the held engine, plain and with forward-sensitivity columns: sets CVODES up,
// and hands the run to held::run (src/held_engine.cpp).

#include "held_run_parts.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bngsim {

// The last instant of the plan whose time a column moves; -inf where none does. run()
// leaves its ladder alone while one lies ahead (see HeldColumns).
static double last_instant_a_column_moves(const HeldPlan &plan) {
    const auto moves = [](const std::vector<double> &tau) {
        return std::any_of(tau.begin(), tau.end(), [](double v) { return v != 0.0; });
    };
    double last = -std::numeric_limits<double>::infinity();
    for (const HeldInstant &in : plan.instants) {
        const bool moved =
            std::any_of(in.flips.begin(), in.flips.end(),
                        [&](const HeldFlip &f) { return f.in_rhs && moves(f.tau); }) ||
            std::any_of(in.event_stops.begin(), in.event_stops.end(),
                        [&](const HeldEventStop &e) { return moves(e.tau); });
        if (moved)
            last = std::max(last, in.t);
    }
    return last;
}

CvodeSimulator::Impl::HeldRunParts::HeldRunParts(
    Impl &impl, const HeldSolver &solver, const HeldPlan &plan, const SolverOptions &opts,
    double t_start, const std::vector<double> &t_out, WallClockBudget &budget, HeldRows &rows,
    const NetworkModel::EventCarry *before, SensitivityState *sens, std::vector<std::string> names)
    : solver_(solver), plan_(plan), branches_(plan.branches) {
    HeldRootRuntime *roots = nullptr;
    if (!plan.roots.empty() || !plan.event_roots.empty() || !plan.dependents.empty() ||
        !plan.at_rows.empty() || !plan.refusals.empty()) {
        roots = &roots_.emplace(impl.compile_held_roots(plan));
        roots->branches = &branches_;
        roots->comparisons =
            &comparisons_.emplace(impl.model, plan, [&impl](const std::string &text) {
                return impl.compile_held_expr(text);
            });
    }
    if (!plan.roots.empty() && sens == nullptr) {
        roots->slides = &slides_.emplace(impl.model, solver_, *roots, branches_);
        solver_.data.held_slides = roots->slides;
        if (before != nullptr)
            go_on_sliding(impl.model, t_start, *before);
    }
    HeldEventRuntime *events = nullptr;
    if (impl.model.n_events() > 0) {
        events = &events_.emplace(impl, solver, plan, opts, t_start, t_out.back(),
                                  /*with_columns=*/sens != nullptr);
        events->attach_roots(roots);
        if (sens != nullptr)
            events->attach_branches(&branches_);
    }
    HeldColumnsHost *columns = nullptr;
    if (sens != nullptr)
        columns =
            &columns_.emplace(impl, HeldColumnsHost::Solver{solver.tolerances(), &solver.data},
                              *sens, plan, branches_, std::move(names), roots);
    host_.emplace(impl, solver, plan, budget, branches_, rows, roots, events, columns);
    host_->sync_root_cells(t_start, N_VGetArrayPointer(solver.y));
    std::unique_ptr<HeldColumns> cvodes_columns;
    if (sens != nullptr)
        cvodes_columns = std::make_unique<HeldColumns>(impl, solver, *sens, plan, t_start,
                                                       sens_floor_ladder(*sens, t_start, t_out),
                                                       last_instant_a_column_moves(plan));
    integ_.emplace(impl, solver, budget, t_start, t_out.back(), roots, &branches_,
                   std::move(cvodes_columns));
    if (events != nullptr && events->looks())
        integ_->show_steps([this](double t, const double *x) { host_->look(t, x); });
    put_roots_in_cvodes();
}

// Where the run goes on from one that slid along a surface, it does so too, until the start has
// settled the switches.
void CvodeSimulator::Impl::HeldRunParts::go_on_sliding(NetworkModel &model, double t_start,
                                                       const NetworkModel::EventCarry &before) {
    std::vector<HeldFlip> as_written;
    if (slides_->go_on(t_start, N_VGetArrayPointer(solver_.y), before, as_written))
        set_held_branches(model, branches_, as_written);
}

void CvodeSimulator::Impl::HeldRunParts::put_roots_in_cvodes() {
    const bool any = roots_.has_value() && roots_->n_cvode_roots > 0;
    solver_.data.held_restart_limit = integ_->restart_limit_ptr();
    if (!any)
        return;
    solver_.data.held_roots = &*roots_;
    const int flag = CVodeRootInit(solver_.mem, roots_->n_cvode_roots, cvode_held_root_fn);
    if (flag != CV_SUCCESS)
        throw std::runtime_error("CVodeRootInit failed on the held engine: flag " +
                                 std::to_string(flag));
    in_cvodes_.installed = true;
    CVodeSetNoInactiveRootWarn(solver_.mem);
    roots_->cvode_mem = solver_.mem;
    roots_->sync_directions();
}

// Drops the rows of `result` past the one the run ended on. The time the run ended at.
static double ended_at(const held::RunEnd &end, const TimeSpec &times,
                       const std::vector<double> &t_out, Result &result) {
    if (static_cast<std::size_t>(end.row) + 1 < t_out.size())
        result.truncate(end.row + 1);
    return end.t == t_out.back() ? times.t_end : end.t;
}

// A held run on the warm cache (issues #2052, #2055). Its steps are run_warm's,
// shared with it (prepare_warm, begin_warm_run, WarmRows, watch_poles,
// leave_warm_model_at), so a plan with no instants, no stops and no roots runs
// as run_warm runs, to the bit; between them the loop is held::run.
Result CvodeSimulator::Impl::run_held(const TimeSpec &times, const SolverOptions &opts,
                                      const HeldPlan &plan, bool use_sparse) {
    const int ns = model.n_species();
    // The branches just after the start, before the cache reads the
    // parameters.
    if (!plan.branches.empty())
        model.set_branch_values(plan.branches);

    const WarmSettings settings = prepare_warm(times, opts, use_sparse);
    WarmCache &w = *warm;
    begin_warm_run(times, opts, settings);
    if (!plan.branches.empty() || !plan.event_meta.empty())
        drop_sundials_warnings(w.ctx);
    KeepWarmRoundoffSteps keep_roundoff_steps_on_exit{*this, w};
    KeepClampKept keep_clamp_kept_on_exit{*this, w.user_data};

    WallClockBudget budget(opts.timeout_seconds);
    w.user_data.budget = budget;
    w.user_data.rhs_calls = 0;

    const std::vector<double> t_out = times.output_times();
    Result result;
    WarmRows rows(model, w, result, opts, static_cast<int>(t_out.size()));

    PoleGuardWatch pole_watch;
    WarmPoleWatchOff pole_watch_off{w.user_data, w.valid, w.cvode_mem, w.ctx,
                                    w.rtol,      w.atol,  w.atol_vec,  ns};
    watch_poles(pole_watch, pole_watch_off);

    const HeldSolver solver{
        w.cvode_mem,         w.ctx,  w.y,    w.LS,       w.user_data,
        w.codegen_param_buf, w.rtol, w.atol, w.atol_vec, std::max(1, w.max_steps)};
    HeldPlainRows held_rows(*this, w, rows);
    HeldRunParts parts(*this, solver, plan, opts, times.t_start, t_out, budget, held_rows,
                       model.event_carry_for(times.t_start, model.n_events()));
    HeldEnds ends(*this, solver, opts, held_rows, rows.obs_buf);
    const held::RunEnd end = parts.run(t_out, ends);

    record_solver_stats(w.cvode_mem, w.LS, result);
    ends.report(result);
    const double t_end = ended_at(end, times, t_out, result);
    leave_warm_model_at(t_end, held_rows.last(), ns);
    parts.publish_event_carry(t_end);
    w.valid = true;
    return result;
}

// ─── A frame that keeps another switch's singular power (issue #2054) ───────
//
// A column in its frame moves the clock with its parameter at the frame's c,
// and that removes from its forcing the singular powers whose edge moves at
// that c. A power whose edge is crossed on the same instant, on the side of it
// the frame runs on, and that moves at another rate, is not removed: its
// unbounded derivative is the frame's forcing up to the instant, or after it.
// Two windows closing at t = 7 as (1 - s)^0.1, each with parameters of its
// own, gave dX/dD2 = -0.04 for 0.38 with no error. A column that would be in
// such a frame is refused, ahead of the run. The previous engine refuses every
// column in a frame at a closing edge that shares its instant with another
// switch; a column with no case at the instant's rates is in no frame there,
// and is given.
//
// The frames are those HeldFrames enters. After an instant, a
// column runs in the frame entries_at() picks there. Before it, in the frame
// ahead_of() picks for it, or in the one it entered at the last instant it
// restarted at, where that runs on to this one; it is counted wherever it
// might. It restarts only at an instant with a flip the system reads: one
// whose flips only an output reads, it runs straight through. A smooth
// pulse's stop between the two ends it. A power is on the side of its edge
// bngsim_codegen_slot_power() gives: a window's closing power before the
// instant, its opening power after it.

namespace {

// What the generated code says of the frames of a run's columns, and the frame each is in.
class FramesOfColumns {
  public:
    // The sides of an instant a singular power is on, as bngsim_codegen_slot_power() gives them.
    enum : int { kBefore = 1, kAfter = 2 };

    // The frames of one column at an instant, by their c, NaN where there is none.
    struct AtInstant {
        double after; // entered there
        double ahead; // entered ahead of it
        double prior; // entered at the instant before, and running on to this one
    };

    FramesOfColumns(const ComovingFrames &frames, const std::vector<int> &plist, int n_p,
                    CodegenComovingCaseFn case_fn, CodegenComovingApproachFn approach_fn)
        : frames_(frames), plist_(plist), case_fn_(case_fn), approach_fn_(approach_fn),
          entered_(static_cast<size_t>(std::max(n_p, 0)), none()) {}

    static double moves(const HeldFlip &fl, int c) {
        return fl.in_rhs && !fl.moves.empty() ? fl.moves[static_cast<size_t>(c)] : 0.0;
    }
    static bool same_rate(double shift, double m) {
        return std::fabs(shift - m) <= 1e-9 * std::max(1.0, std::fabs(shift));
    }

    void leave_all() { std::fill(entered_.begin(), entered_.end(), none()); }

    // The frames of column `c` at `in`, which it then has entered its frame at.
    AtInstant at(const HeldInstant &in, int c) {
        AtInstant out{none(), none(), entered_[static_cast<size_t>(c)]};
        // As entries_at() and ahead_of() pick them: the first of the
        // instant's crossings the column moves at the c of a case of its
        // parameter, that case not idle (after) or approached (ahead).
        for (const HeldFlip &fl : in.flips) {
            const double m = moves(fl, c);
            if (m == 0.0 || !std::isfinite(m)) {
                continue;
            }
            pick(plist_[static_cast<size_t>(c)], m, out);
            if (!std::isnan(out.after) && !std::isnan(out.ahead)) {
                break;
            }
        }
        // The frame entered at the instant before runs on to this one only
        // where it owns it (frames_own()): its c is the rate the column
        // moves one of this instant's crossings at. Else it is left at a
        // stop ahead of the instant, or the restart is refused as too soon
        // after its entry (comoving_check_age()).
        if (!std::isnan(out.prior) &&
            std::none_of(in.flips.begin(), in.flips.end(),
                         [&](const HeldFlip &fl) { return same_rate(out.prior, moves(fl, c)); })) {
            out.prior = none();
        }
        entered_[static_cast<size_t>(c)] = out.after;
        return out;
    }

    // Whether a power on `sides` of the instant, whose edge a column moves at the rate `m`, is
    // left in the forcing of one of the column's `frames`.
    static bool keep(const AtInstant &frames, int sides, double m) {
        const auto keeps = [&](double shift) { return !std::isnan(shift) && !same_rate(shift, m); };
        return ((sides & kAfter) != 0 && keeps(frames.after)) ||
               ((sides & kBefore) != 0 && (keeps(frames.ahead) || keeps(frames.prior)));
    }

  private:
    static double none() { return std::numeric_limits<double>::quiet_NaN(); }

    // Of the cases of `param`, those at the rate `m`.
    void pick(int param, double m, AtInstant &out) const {
        for (int k = 0; k < 64; ++k) {
            double shift = 0.0;
            const int case_idx = case_fn_(param, k, frames_.param_values, &shift);
            if (case_idx < 0) {
                return;
            }
            if (!same_rate(shift, m)) {
                continue;
            }
            const int doing =
                approach_fn_ != nullptr ? approach_fn_(case_idx, frames_.param_values) : 0;
            if (std::isnan(out.after) && (doing & kComovingIdle) == 0) {
                out.after = shift;
            }
            if (std::isnan(out.ahead) && (doing & kComovingApproached) != 0) {
                out.ahead = shift;
            }
        }
    }

    const ComovingFrames &frames_;
    const std::vector<int> &plist_;
    const CodegenComovingCaseFn case_fn_;
    const CodegenComovingApproachFn approach_fn_;
    std::vector<double> entered_;
};

[[noreturn]] void refuse_a_kept_power(const std::string &name, double t) {
    std::ostringstream msg;
    msg << "Forward sensitivity: the column of parameter '" << name
        << "' is carried across the switch time at t=" << std::setprecision(17) << t
        << " in a frame that moves with one of the switches there: the edge of a "
           "rate law's power that is singular at this run's values (an exponent "
           "under 1). Another switch at the same time is the edge of such a power "
           "too, on the side of it the frame runs on, and the column moves that one "
           "at another rate. No single frame takes both powers out of the column, "
           "and its forcing is unbounded at the edge. Separate the two times, or "
           "drop '"
        << name << "' from sensitivity_params.";
    throw SensitivityRefusedForParameters(msg.str());
}

} // namespace

void CvodeSimulator::Impl::held_refuse_a_frame_that_keeps_a_power(const SensitivityState &sens,
                                                                  const HeldPlan &plan) {
    const ComovingFrames &frames = sens.comoving;
    if (!frames.enabled || codegen_slot_power_fn == nullptr ||
        codegen_comoving_case_fn == nullptr || frames.param_values == nullptr) {
        return;
    }
    const std::vector<int> &slots = model.branch_parameters();
    FramesOfColumns columns(frames, sens.plist, sens.n_p, codegen_comoving_case_fn,
                            codegen_comoving_approach_fn);
    // A smooth pulse's stop restarts the run too, and leaves every frame
    // (restart() enters none there, and plan_frame_stop() leaves them short of
    // it): no frame runs on across one.
    std::vector<double> pulse_stops(plan.stops);
    std::sort(pulse_stops.begin(), pulse_stops.end());
    double last = -std::numeric_limits<double>::infinity();
    for (const HeldInstant &in : plan.instants) {
        // The integrator restarts only at an instant with a flip the system
        // reads (crossings_): at any other, its frames run straight through.
        if (std::none_of(in.flips.begin(), in.flips.end(),
                         [](const HeldFlip &fl) { return fl.in_rhs; })) {
            continue;
        }
        // A stop on the double of this instant, or of the one before, is that
        // instant's restart.
        const auto stop = std::upper_bound(pulse_stops.begin(), pulse_stops.end(), last);
        if (stop != pulse_stops.end() && *stop < in.t) {
            columns.leave_all();
        }
        last = in.t;
        // The instant's switches that are the edge of a singular power, and
        // the sides of the instant such powers are on.
        std::vector<std::pair<const HeldFlip *, int>> edges;
        for (const HeldFlip &fl : in.flips) {
            if (fl.in_rhs && fl.slot >= 0 && static_cast<size_t>(fl.slot) < slots.size()) {
                const int sides = codegen_slot_power_fn(slots[static_cast<size_t>(fl.slot)], in.t,
                                                        frames.param_values);
                if (sides != 0) {
                    edges.emplace_back(&fl, sides);
                }
            }
        }
        for (int c = 0; c < sens.n_p; ++c) {
            const FramesOfColumns::AtInstant at = columns.at(in, c);
            for (const auto &[edge, sides] : edges) {
                if (!FramesOfColumns::keep(at, sides, FramesOfColumns::moves(*edge, c))) {
                    continue;
                }
                const int param = sens.plist[static_cast<size_t>(c)];
                const auto &params = model.parameters();
                refuse_a_kept_power(param >= 0 && static_cast<size_t>(param) < params.size()
                                        ? params[static_cast<size_t>(param)].name
                                        : std::string("?"),
                                    in.t);
            }
        }
    }
}

// The plan's τ of a crossing on a counter clock read the clock's rows of the
// columns where the run starts (HeldPlan::start_rows). They are worked out in
// Python from what the run seeds its columns with, so the two are held to
// agree here, before a step: a τ read off other rows would be a jump of the
// wrong size, with nothing else to show it.
static void require_the_plans_start(const NetworkModel &model, const HeldPlan &plan,
                                    const SensitivityState &sens, const double *cols) {
    const auto nc = static_cast<std::size_t>(sens.n_total);
    const int ns = model.n_species();
    if (plan.start_rows.size() != plan.start_species.size() * nc)
        throw std::invalid_argument("run_held: the plan has " +
                                    std::to_string(plan.start_rows.size()) + " start rows for " +
                                    std::to_string(plan.start_species.size()) + " species and " +
                                    std::to_string(nc) + " columns");
    for (std::size_t k = 0; k < plan.start_species.size(); ++k) {
        const int i = plan.start_species[k];
        if (i < 0 || i >= ns)
            throw std::invalid_argument("run_held: the plan's start rows name species " +
                                        std::to_string(i) + " of " + std::to_string(ns));
        for (std::size_t j = 0; j < nc; ++j) {
            const double planned = plan.start_rows[k * nc + j];
            const double seeded =
                cols[j * static_cast<std::size_t>(ns) + static_cast<std::size_t>(i)];
            if (std::fabs(planned - seeded) <=
                1e-12 * std::max({1.0, std::fabs(planned), std::fabs(seeded)}))
                continue;
            std::ostringstream msg;
            msg << std::setprecision(17) << "run_held: the plan's jumps read the start of column "
                << j << " at species '" << model.species()[static_cast<std::size_t>(i)].name
                << "' as " << planned << ", and the run seeds it with " << seeded
                << ". The two must agree; this is a bug in bngsim.";
            throw std::logic_error(msg.str());
        }
    }
}

// The records an earlier run kept: the run registers no switch, root or event, so all of
// them are empty.
void CvodeSimulator::Impl::begin_held_columns_records(const double *y_start, int ns) {
    state_switch_rxns.clear();
    state_switch_all.clear();
    state_switch_consumed.clear();
    clock_instants.clear();
    clock_instant_moves.clear();
    clock_instant_species.clear();
    clock_instant_threshold.clear();
    begin_run_records(y_start, ns);
    held_equalities.clear();
    last_fixed_restart_t = std::numeric_limits<double>::quiet_NaN();
    last_moving_restart_t = std::numeric_limits<double>::quiet_NaN();
    rate_constant.clear();
    exact_species.clear();
    residual_plan_set = false;
}

// As the previous engine refuses them: a column that moves the edge of a
// singular power and has no case for it (issue #1003), at every crossing
// of the plan, ahead of the run as run() does for a crossing of the time
// and at the crossing as its event path does for one of a clock (whose
// initial-value columns move it too); and a column that moves a counter
// under a singular power from the start (issue #948).
void CvodeSimulator::Impl::refuse_held_columns_ahead(SensitivityState &sens, const HeldPlan &plan,
                                                     double t_start, double *y,
                                                     CvodeUserData &user_data) {
    for (const HeldInstant &in : plan.instants)
        for (const HeldFlip &fl : in.flips)
            if (fl.in_rhs && fl.moves.size() == static_cast<std::size_t>(sens.n_total)) {
                comoving_refuse_without_a_case(sens, in.t, fl.moves);
                // Issue #958: with the frames off for the model's events, a
                // column that would have entered one at this switch time is
                // refused ahead of the run, as run() refuses it.
                if (sens.comoving.off_for_events)
                    comoving_refuse_without_a_frame(sens, in.t, fl.moves, 1e-9);
            }
    held_refuse_a_frame_that_keeps_a_power(sens, plan);
    if (sens.n_total > 0 && !sens.comoving.counters_under_a_power.empty())
        comoving_refuse_counters_moved_at_start(sens, model.n_species(), t_start, y, user_data);
}

void CvodeSimulator::Impl::leave_held_columns_at(double final_t, const TimeSpec &times,
                                                 const SolverOptions &opts, const double *last_row,
                                                 const CvodeUserData &user_data,
                                                 SensitivityState &sens, HeldRunParts &parts,
                                                 const std::vector<double> *before_jump) {
    const int ns = model.n_species();
    std::vector<double> y_final(last_row, last_row + ns);
    comoving_finish(sens, ns, final_t, y_final.data());
    // How the columns jumped at the end, for a run that goes on from it.
    NetworkModel::SensSeedEnd end;
    end.knows_jump = before_jump != nullptr;
    if (end.knows_jump && !before_jump->empty()) {
        const auto np = static_cast<std::size_t>(sens.n_p);
        const auto un = static_cast<std::size_t>(ns);
        end.before.resize(un * np);
        for (std::size_t j = 0; j < np; ++j)
            for (std::size_t i = 0; i < un; ++i)
                end.before[i * np + j] = (*before_jump)[j * un + i];
    }
    write_final_state_back(opts, ns, y_final.data(), final_t, sens, std::move(end));
    // Issue #1298, as run() carries them.
    if (sens.n_p > 0) {
        const bool kept =
            user_data.keep_put_below && user_data.put_below.size() == static_cast<std::size_t>(ns);
        model.add_carried_marks(y_final, kept ? user_data.put_below : std::vector<char>{});
    }
    if (!parts.publish_event_carry(final_t)) {
        // ...and the event state that goes with it (issue #693): none, as run()
        // publishes for a model with no events.
        NetworkModel::EventCarry carry;
        carry.valid = true;
        carry.t = final_t;
        const bool continued = model.event_carry_for(times.t_start, 0) != nullptr;
        model.publish_event_carry(std::move(carry), continued);
    }
}

// The columns `seeded` of a run that goes on from the last, as they were before that run's switches
// jumped them at its end: those of the species whose columns it left as they are. Empty where it
// does not go on, or that is not known.
static std::vector<double> before_the_last_jump(const NetworkModel &model, const HeldPlan &plan,
                                                const SensitivityState &sens,
                                                const double *seeded) {
    const NetworkModel::SensSeedEnd &end = model.pending_sens_seed_end();
    const std::vector<double> &seed = model.pending_sens_seed();
    if (!plan.goes_on || !end.knows_jump)
        return {};
    const auto ns = static_cast<std::size_t>(model.n_species());
    const auto np = static_cast<std::size_t>(sens.n_p);
    std::vector<double> out(seeded, seeded + ns * static_cast<std::size_t>(sens.n_total));
    if (end.before.size() != ns * np || end.after.size() != seed.size())
        return out;
    for (std::size_t i = 0; i < ns; ++i) {
        const auto row = static_cast<std::ptrdiff_t>(i * np);
        if (!std::equal(seed.begin() + row, seed.begin() + row + static_cast<std::ptrdiff_t>(np),
                        end.after.begin() + row))
            continue; // set since, to what these columns do not move
        for (std::size_t j = 0; j < np; ++j)
            out[j * ns + i] = end.before[i * np + j];
    }
    return out;
}

// A held run with forward-sensitivity columns (issue #2052): run()'s setup
// for a sensitivity run, its row 0, and its teardown, in run()'s order and by
// its own steps, with held::run between them. A plan with no instants and no
// stops runs as run() runs the model, to the bit.
Result CvodeSimulator::Impl::run_held_columns(const TimeSpec &times, const SolverOptions &opts,
                                              const HeldPlan &plan, bool use_sparse) {
    const int ns = model.n_species();
    // The branches just after the start, before the run reads the parameters.
    if (!plan.branches.empty())
        model.set_branch_values(plan.branches);

    WallClockBudget budget(opts.timeout_seconds);
    const double rtol_run = run_rtol;
    const double atol_run = run_atol;
    const std::vector<double> &atol_v = resolve_atol_vec(opts);
    const int max_steps_run = (opts.max_steps > 0) ? opts.max_steps : max_steps;
    const std::vector<double> t_out = times.output_times();
    const int n_out = static_cast<int>(t_out.size());

    // As run() builds it: the declaration order is the teardown order,
    // reversed, and codegen_param_buf outlives the loop.
    SunContextGuard ctx;
    NVectorGuard y;
    CvodeMemGuard cvode_mem;
    CvodeUserData user_data{&model};
    std::vector<double> codegen_param_buf;
    create_cvode_core(times, opts, ns, rtol_run, atol_run, atol_v, max_steps_run, ctx, y, cvode_mem,
                      user_data, codegen_param_buf);
    if (!plan.branches.empty() || !plan.event_meta.empty())
        drop_sundials_warnings(ctx);
    user_data.budget = budget;
    start_clamp_kept(opts, user_data);
    KeepClampKept keep_clamp_kept_on_exit{*this, user_data};
    const std::vector<double> y_start(y.data(), y.data() + ns);
    run_cvode_mem = cvode_mem;
    struct KeepRoundoffSteps {
        Impl &impl;
        void *cvode_mem;
        ~KeepRoundoffSteps() { impl.keep_roundoff_steps(cvode_mem); }
    } keep_roundoff_steps_on_exit{*this, cvode_mem};

    validate_jacobian_option(opts, user_data);
    SUNMatrixGuard A_guard;
    SUNLinSolGuard LS_guard;
    const int desired_linear_solver = choose_linear_solver_kind(use_sparse, opts, ns);
    setup_linsol_and_jac(cvode_mem, ctx, y, A_guard, LS_guard, opts, user_data, use_sparse, ns,
                         desired_linear_solver);

    SensitivityState sens;
    setup_forward_sensitivities(times, opts, ns, rtol_run, atol_run, atol_v, y, cvode_mem,
                                user_data, sens);

    Result result;
    allocate_run_result(result, opts, n_out, sens.n_p, sens.n_ic);
    OutputSensitivities outputs(model, result, user_data, sens, n_out);

    user_data.event_dormant = nullptr;
    begin_held_columns_records(y_start.data(), ns);
    setup_comoving_frames(sens, ns, model.n_events(), user_data);

    // Issue #1339, as run() watches it.
    PoleGuardWatch pole_watch;
    if (!model.pole_guards().empty())
        pole_watch_install(pole_watch, pole_plan_now(), user_data, cvode_mem, y, rtol_run, atol_run,
                           atol_v);

    // The columns by name, for the refusals.
    std::vector<std::string> columns;
    for (const std::string &p : opts.sensitivity.param_names)
        columns.push_back(p);
    for (const std::string &sp : opts.sensitivity.ic_species_names)
        columns.push_back("the initial value of " + sp);

    refuse_held_columns_ahead(sens, plan, times.t_start, y.data(), user_data);

    const HeldSolver solver{
        cvode_mem,         ctx,      y,        LS_guard, user_data,
        codegen_param_buf, rtol_run, atol_run, atol_v,   std::max(1, max_steps_run)};
    HeldColumnRows rows(*this, solver, sens, result, outputs);
    HeldRunParts parts(*this, solver, plan, opts, times.t_start, t_out, budget, rows,
                       /*before=*/nullptr, &sens, std::move(columns));
    require_the_plans_start(model, plan, sens, parts.integrator().sensitivities());
    HeldEnds ends(*this, solver, opts, rows, rows.observables());
    const std::vector<double> before =
        before_the_last_jump(model, plan, sens, parts.integrator().sensitivities());
    const held::RunEnd end = parts.run(t_out, ends, before.empty() ? nullptr : &before);
    parts.integrator().finish();

    record_solver_stats(cvode_mem, LS_guard, result);
    for (const Result::OneSidedSwitch &entry : parts.one_sided())
        result.add_one_sided_switch(entry);
    ends.report(result);
    leave_held_columns_at(ended_at(end, times, t_out, result), times, opts, rows.last(), user_data,
                          sens, parts, end.knows_jump ? &end.before_jump : nullptr);
    return result;
}

} // namespace bngsim
