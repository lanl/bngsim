// The model behind held::run's questions (held::Host): the branch slots, the rooted
// surfaces, the events and the output rows, for a plain run and for one that carries
// forward-sensitivity columns.

#pragma once

#include "bngsim/nonneg_clamp.hpp"
#include "cvode_impl.hpp"
#include "held_columns_host.hpp"
#include "held_engine.hpp"
#include "held_events.hpp"
#include "held_roots.hpp"
#include "held_screen.hpp"
#include "held_timers.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bngsim {

// ─── The output rows ────────────────────────────────────────────────────────
//
// A row is recorded from a copy of the state: the assignment rules' species are copied
// back into it, which must not reach the state a restart is handed. The copy is the last
// row, which the model is left at.
class CvodeSimulator::Impl::HeldRows {
  public:
    explicit HeldRows(int n_species) : row_(static_cast<std::size_t>(n_species)) {}
    virtual ~HeldRows() = default;
    HeldRows(const HeldRows &) = delete;
    HeldRows &operator=(const HeldRows &) = delete;

    // Row `i` at `t`, from the state `x` and the columns `s` (null in a plain run).
    void add(int i, double t, const double *x, const double *s) {
        std::copy(x, x + row_.size(), row_.begin());
        record(i, t, s);
    }
    const double *last() const { return row_.data(); }

  protected:
    // Records row_.
    virtual void record(int i, double t, const double *s) = 0;

    std::vector<double> row_;
};

// A plain run's rows, recorded as run_warm records them.
class CvodeSimulator::Impl::HeldPlainRows final : public HeldRows {
  public:
    HeldPlainRows(Impl &impl, WarmCache &w, WarmRows &rows)
        : HeldRows(impl.model.n_species()), impl_(impl), w_(w), rows_(rows) {}

  private:
    void record(int i, double t, const double *s) override;

    Impl &impl_;
    WarmCache &w_;
    WarmRows &rows_;
};

// The rows of a run with columns, recorded as run() records a sensitivity run's.
class CvodeSimulator::Impl::HeldColumnRows final : public HeldRows {
  public:
    HeldColumnRows(Impl &impl, const HeldSolver &solver, SensitivityState &sens, Result &result,
                   OutputSensitivities &outputs);
    // The observables at the last row.
    const std::vector<double> &observables() const { return observables_; }

  private:
    void record(int i, double t, const double *s) override;

    Impl &impl_;
    const HeldSolver solver_;
    SensitivityState &sens_;
    Result &result_;
    OutputSensitivities &outputs_;
    const std::vector<std::pair<int, int>> ar_copyback_;
    std::vector<double> observables_;
    std::vector<const double *> column_ptrs_;
    NVectorGuard row_view_;
};

// ─── The host ───────────────────────────────────────────────────────────────

// The one class serves both kinds of run. In a run with columns (`columns` is not null)
// CVODES leaves the model at a parameter it moved for a column, so the run's own values
// are put back before the model is read.
class CvodeSimulator::Impl::HeldHost final : public held::Host {
  public:
    // `branches` are the values the slots hold, which the root functions, the events and
    // the integrator read too. `roots`, `events` and `columns` may be null.
    HeldHost(Impl &impl, const HeldSolver &solver, const HeldPlan &plan, WallClockBudget &budget,
             std::vector<double> &branches, HeldRows &rows, HeldRootRuntime *roots,
             HeldEventRuntime *events, HeldColumnsHost *columns)
        : model_(impl.model), solver_(solver), plan_(plan), budget_(budget), branches_(branches),
          rows_(rows), roots_(roots), events_(events), columns_(columns), timers_(impl, plan),
          n_(impl.model.n_species()) {}

    // ── The run ─────────────────────────────────────────────────────────────

    void flip(const std::vector<HeldFlip> &flips) override;
    double branch(int slot) const override { return held_branch(branches_, slot); }
    void row_branches(const std::vector<HeldFlip> &flips) override {
        set_held_branches(model_, branches_, flips);
    }
    void row(int i, double t, const double *x, const double *s) override { rows_.add(i, t, x, s); }
    void in_band(double t_now, double t, const double *x) override;
    void require_finite(double t, const double *x, const double *f, const double *fs) override;
    void require_finite_before(double t, const double *x, const double *f,
                               const std::vector<HeldFlip> &flips) override;
    void tick() override {
        if (budget_.active())
            budget_.check();
    }
    bool one_instant(double a, double b) const override { return one_switch_instant(a, b); }

    // ── Rooted surfaces (issue #2055) ───────────────────────────────────────

    int n_roots() const override {
        return roots_ != nullptr ? static_cast<int>(roots_->roots.size()) : 0;
    }
    double eval_root(int r, double t, const double *x) override {
        restore_nominal();
        return held_eval_root(model_, roots_, r, t, x);
    }
    void eval_roots(double t, const double *x, std::vector<double> &u) override {
        restore_nominal();
        held_eval_roots(model_, roots_, t, x, u);
    }
    void eval_root_grad(int r, double t, const double *x, std::vector<int> &species,
                        std::vector<double> &gx, double &gt, bool evaluated) override {
        if (!evaluated)
            restore_nominal();
        held_eval_root_grad(model_, roots_, r, t, x, species, gx, gt, evaluated);
    }
    double eval_roundn_scale(int r, int slot_idx, double t, const double *x) override {
        restore_nominal();
        return held_eval_roundn_scale(model_, roots_, r, slot_idx, t, x);
    }
    bool update_dependents(double t, const double *x, bool &rhs_changed) override {
        restore_nominal();
        return held_update_dependents(model_, roots_, branches_, t, x, rhs_changed);
    }
    bool read_at_row(double t, const double *x) override {
        return held_read_at_row(model_, roots_, branches_, t, x);
    }
    void sync_root_cells(double t, const double *x) override;
    void check_departing_refusals(double t, const double *x,
                                  const std::vector<RootHit> &hits) override {
        restore_nominal();
        held_check_departing_refusals(model_, roots_, branches_, t, x, hits);
    }
    void check_departing_instant_refusals(double t, const double *x, const HeldInstant &instant,
                                          const HeldClocks *clocks) override {
        restore_nominal();
        check_departing_instant_d8(model_, roots_, branches_, t, x, instant, clocks);
    }
    double root_tolerance(int r, const double *x, const std::vector<int> &species,
                          const std::vector<double> &gx) override;
    void lift_surfaces(double t, const double *x) override {
        restore_nominal();
        held_lift_surfaces(solver_, roots_, t, x);
    }
    bool lifted(int r) const override {
        return roots_->roots[static_cast<std::size_t>(r)].lift != 0.0;
    }
    void check_rest(double t, double t_prev, double t_end, const double *x, bool from_root,
                    const std::vector<RootHit> &hits) override;
    // Has a state at rest on a surface go on, on the branch it is on: a solve for a steady state
    // looks for one (issue #2058).
    void take_rest() {
        takes_rest_ = true;
        if (events_ != nullptr)
            events_->take_rest();
    }
    // CVODES has taken a step to (t, x), with no crossing on it.
    void look(double t, const double *x) {
        restore_nominal();
        events_->look(t, x);
    }
    bool same_surface(double t, const double *x, int r, int other, int &way) override;
    bool stays_at_0(int i) const override {
        return nonneg_clamp_mask_of(model_)[static_cast<std::size_t>(i)] != 0;
    }
    held::Slides *slides() override;
    [[noreturn]] void refuse_slide(double t, const std::vector<int> &slots) override;
    [[noreturn]] void refuse_branch_not_unique(double t, const std::vector<int> &slots) override {
        held_throw_branch_not_unique(t, slots);
    }

    // ── Events (issue #2056) ────────────────────────────────────────────────

    int n_events() const override { return events_ != nullptr ? events_->n_events() : 0; }
    bool init_events_at_start(double t0, const double *x, std::vector<int> &t0_firing) override {
        restore_nominal();
        return events_ != nullptr && events_->init_at_start(t0, x, t0_firing);
    }
    void finish_events_at_start(double t0, const double *x, bool t0_fired) override {
        restore_nominal();
        if (events_ != nullptr)
            events_->finish_at_start(t0, x, t0_fired);
    }
    double next_pending_event_time() const override {
        return events_ != nullptr ? events_->earliest_pending()
                                  : std::numeric_limits<double>::infinity();
    }
    void on_event_advance(double t, const double *x, bool at_output) override {
        if (events_ != nullptr) {
            restore_nominal();
            events_->on_advance(t, x, at_output);
        }
    }
    void on_event_step(double t, const double *x) override {
        if (events_ != nullptr && events_->watches()) {
            restore_nominal();
            events_->refuse_one_left_behind(t, x);
        }
    }
    bool trigger_turns_on(int ei, double t, const double *x, double row) override {
        restore_nominal();
        return events_ != nullptr && events_->turns_on(ei, t, x, row);
    }
    bool fire_events(double t, double *x, const std::vector<HeldEventStop> &scheduled_stops,
                     const std::vector<RootHit> &root_hits, const std::vector<int> &seed_risers,
                     double root_tol, bool on_crossing,
                     const std::function<void(int)> &on_after_fire, std::vector<int> &fired_events,
                     std::vector<held::HeldEventFireInfo> *fire_records) override {
        restore_nominal();
        return events_ != nullptr &&
               events_->fire_events(t, x, scheduled_stops, root_hits, seed_risers, root_tol,
                                    on_crossing, on_after_fire, fired_events, fire_records);
    }
    std::vector<char> read_triggers(double t, const double *x) override {
        restore_nominal();
        return events_ != nullptr ? events_->read_triggers(t, x) : std::vector<char>{};
    }
    std::vector<char> triggers_held() const override {
        return events_ != nullptr ? events_->triggers_held() : std::vector<char>{};
    }
    void hold_triggers(std::vector<signed char> sides) override {
        if (events_ != nullptr)
            events_->hold_triggers(std::move(sides));
    }
    void hold_bends(std::vector<HeldFlip> bends) override {
        if (events_ != nullptr)
            events_->hold_bends(std::move(bends));
    }
    bool event_moves_schedule(int ei) const override {
        return events_ != nullptr && events_->moves_schedule(ei);
    }
    HeldRescheduleResult reschedule(double t_now, double t_end, const double *x, const double *s,
                                    const std::vector<int> &fired_events, bool with_future,
                                    const std::vector<int> &placed) override;
    bool timer_stops(double t_now, double t_end, const double *x, const std::vector<int> &triggers,
                     std::vector<held::TimerStop> &stops) override {
        return timers_.stops(t_now, t_end, x, triggers, stops);
    }
    void go_on_from(double t, const double *x) override {
        if (events_ != nullptr) {
            restore_nominal();
            events_->go_on_from(t, x);
        }
    }
    void note_event_on_surface(double t, const double *x, int fired_ei) override;

    // ── The columns ─────────────────────────────────────────────────────────

    held::ColumnsHost &columns() override {
        if (columns_ == nullptr)
            throw std::logic_error("run_held: a plain run has no columns to ask about");
        return *columns_;
    }

  private:
    void restore_nominal() {
        if (columns_ != nullptr)
            columns_->restore_nominal();
    }
    // The columns by name, for the refusals: none in a plain run.
    const std::vector<std::string> &column_names() const {
        static const std::vector<std::string> none;
        return columns_ != nullptr ? columns_->names() : none;
    }

    NetworkModel &model_;
    const HeldSolver solver_;
    const HeldPlan &plan_;
    WallClockBudget &budget_;
    std::vector<double> &branches_;
    HeldRows &rows_;
    HeldRootRuntime *roots_;
    HeldEventRuntime *events_;
    HeldColumnsHost *columns_;
    HeldTimers timers_;
    int n_;
    // By surface: the state has been off it by more than its tolerance, so that one at
    // rest within it has arrived there (G9).
    std::vector<char> rest_arrived_;
    bool takes_rest_ = false;
    // The last flips, for the refusals that name them; none before the first.
    std::vector<HeldFlip> flipped_;
    bool has_flipped_ = false;
};

} // namespace bngsim
