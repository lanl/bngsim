// What held::run asks of a run that carries forward-sensitivity columns, beyond what it
// asks of every run (held::ColumnsHost, issues #2055 and #2056): the partials of a surface
// or a trigger in the columns, the derivative of what an event assigns, and an event's
// writes tried out for the order tests.

#pragma once

#include "bngsim/held.hpp"
#include "cvode_impl.hpp"
#include "held_engine.hpp"
#include "held_hypot_corner.hpp"
#include "held_roots.hpp"
#include "held_screen.hpp"
#include "held_turn_search.hpp"

#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace bngsim {

// How far from where an event fired its trigger's turn may be found beside the solver's
// error, of the time.
inline constexpr double kSameTurn = 1e-9;

class CvodeSimulator::Impl::HeldColumnsHost final : public held::ColumnsHost {
  public:
    // What it reads of the solver. `data` is null on run()'s own loop, which asks for
    // stepping_event_tau alone.
    struct Solver {
        const held::Tolerances tol;
        CvodeUserData *data = nullptr;
    };
    // `branches` are the values the slots hold. `names` are the columns, for the refusals.
    // `roots` may be null.
    HeldColumnsHost(Impl &impl, const Solver &solver, SensitivityState &sens, const HeldPlan &plan,
                    const std::vector<double> &branches, std::vector<std::string> names,
                    HeldRootRuntime *roots)
        : impl_(impl), solver_(solver), sens_(sens), plan_(plan), branches_(branches),
          names_(std::move(names)), roots_(roots), n_(impl.model.n_species()),
          corners_(impl.model) {}

    const std::vector<std::string> &names() const { return names_; }

    // Puts back the parameters' own values, where CVODES or a difference moved one, and
    // the branch slots at what they hold now.
    void restore_nominal();

    // The names of the columns `which`, for a message.
    std::string listed(const std::vector<int> &which) const;
    [[noreturn]] void refuse_columns(double t, const std::vector<int> &at_a_tie,
                                     const std::vector<int> &no_tau,
                                     const held::Crossers &there) override;
    void note_one_sided(double t, const std::vector<int> &columns) override {
        one_sided_.push_back({t, columns, std::vector<int>(columns.size(), 1)});
    }
    const std::vector<Result::OneSidedSwitch> &one_sided() const { return one_sided_; }
    void refuse_columns_off_corners(double t, double ran, const double *x,
                                    const double *s) override;

    // ── Rooted surfaces ─────────────────────────────────────────────────────

    void eval_root_gp(int r, double t, const double *x, std::vector<double> &gp) override;
    double root_tol_g(int r, const double *x, const std::vector<int> &species,
                      const std::vector<double> &gx) const override;
    void eval_gdot_column_moves(int r, double t, const double *x, const double *s,
                                std::vector<int> &moving_cols) override;
    void check_root_comoving(double t, const std::vector<double> &tau) override;

    // ── Events ──────────────────────────────────────────────────────────────

    held::HeldEventRootTau eval_event_root_tau(int event_idx, double t, double t_span,
                                               const double *x, const double *s,
                                               const std::vector<double> &f_before,
                                               const std::vector<double> &f_scale,
                                               const std::vector<std::size_t> &f_terms) override;
    // The same for the default engine, which has no plan, at a trigger that steps where it
    // turns (issue #1804): each column's shift of the time, looked for by moving the state and
    // the parameter along it. Refuses the columns the time does not move smoothly with.
    std::vector<double> stepping_event_tau(int event_idx, double t, double t_span, const double *x,
                                           const double *s, const std::vector<double> &f_before);
    double event_jump_rel_tol() const override { return kEventJumpRelTol; }
    bool is_the_same(int j, const std::vector<double> &x, const std::vector<double> &x_after,
                     const double *s, const std::vector<double> &s_after) const override;
    void move_by_error(int j, std::vector<double> &x, double *s) const override;
    void build_event_fire_jacobian(double t, const held::HeldEventFireInfo &info,
                                   const std::vector<char> &assigned_before,
                                   const std::vector<char> &species_moves, bool any_tau_moves,
                                   crossing::Fire &out) override;
    void eval_event_apply(double t, const std::vector<double> &x_read, int event_idx,
                          std::vector<double> &x_target) override;
    void eval_event_triggers(double t, const std::vector<double> &x,
                             std::vector<char> &truths) override;
    bool events_move_triggers() override;
    const Flags &flags_of(int event) override;
    double eval_event_priority(double t, const std::vector<double> &x, int event_idx) override;

  private:
    // One fire's assignments, differentiated where their values were read.
    class FireDerivative;

    bool has_surface(int r) const {
        return roots_ != nullptr && r >= 0 &&
               static_cast<std::size_t>(r) < roots_->plan->roots.size();
    }
    double &parameter(int idx) {
        auto &params = const_cast<std::vector<Parameter> &>(impl_.model.parameters());
        return params[static_cast<std::size_t>(idx)].value;
    }
    void refresh_volume_factors();
    // What follows from parameter `idx`, just moved: every derived parameter but it, and
    // the volumes.
    void follow_parameter(int idx) {
        impl_.model.refresh_derived_params(idx);
        refresh_volume_factors();
    }
    // The partials of `value` in the parameter columns, by differences about (t, x), with
    // the model left there. `value` reads the model as it stands.
    void difference_in_parameters(double t, const double *x, const std::function<double()> &value,
                                  std::vector<double> &gp);

    // The partials of an event's trigger residual at (t, x), where the model stands.
    struct TriggerPartials {
        std::vector<int> species;
        std::vector<double> gx;
        double gt = 0.0;
        std::vector<double> gp;
    };
    TriggerPartials trigger_partials(std::size_t event_root, double t, const double *x);
    bool steps_before(int residual_id, double t, const double *x, const std::vector<double> &f,
                      double residual, double gdot, double back);

    // `out.tau` for event `event_idx`, whose trigger turned near (t, x), found by looking for the
    // turn along the flows `f` with each column's things moved. NaN for a column that moves
    // what the trigger reads where the turn does not move smoothly with it.
    void find_event_tau(int event_idx, double t, double t_span, const double *x, const double *s,
                        const std::vector<double> &f, held::HeldEventRootTau &out);
    class MovedTrigger;
    double spread_of_turn(MovedTrigger &trigger, const held::TurnSearch &search, double away,
                          double reach, const double *x) const;

    Impl &impl_;
    const Solver solver_;
    SensitivityState &sens_;
    const HeldPlan &plan_;
    const std::vector<double> &branches_;
    const std::vector<std::string> names_;
    HeldRootRuntime *roots_;
    int n_;
    HypotCorners corners_;
    std::vector<Result::OneSidedSwitch> one_sided_; // in the order of their times
    std::optional<bool> events_move_triggers_;      // once asked
    std::map<int, Flags> flags_;                    // of the events asked of
    Flags find_flags(int event) const;
};

} // namespace bngsim
