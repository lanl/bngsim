// The roots of a held run that read the time alone. See held_clock.hpp.

#include "held_clock.hpp"

#include "held_engine.hpp"
#include "held_screen.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace bngsim {

CvodeSimulator::Impl::HeldClock::HeldClock(Impl &impl, const HeldSolver &solver,
                                           const HeldRootRuntime &roots,
                                           const SensitivityState *sens, double t0, double t_end)
    : impl_(impl), solver_(solver), roots_(roots), sens_(sens), t_end_(t_end),
      cell_((t_end - t0) / static_cast<double>(held::kHeldClockRunCells)),
      functions_(static_cast<std::size_t>(roots.n_cvode_roots)) {
    for (int j = 0; j < roots.n_cvode_roots; ++j) {
        if (!roots.reads_time_alone(j))
            continue;
        Function &f = functions_[static_cast<std::size_t>(j)];
        const int event = roots.slot_to_event_root[static_cast<std::size_t>(j)];
        int expression = -1;
        if (event >= 0) {
            f.event = &roots.event_roots[static_cast<std::size_t>(event)];
            expression = f.event->has_residual
                             ? f.event->residual_id
                             : impl.model.events()[static_cast<std::size_t>(f.event->event_idx)]
                                   .trigger_expr_idx;
        } else {
            int surface = -1;
            roots.decode_cvode_slot(j, surface, f.boundary);
            f.root = &roots.roots[static_cast<std::size_t>(surface)];
            expression = f.root->residual_id;
        }
        f.reads = &impl.model.kept_read_plan({expression});
    }
}

void CvodeSimulator::Impl::HeldClock::inputs_may_have_changed() {
    for (Function &f : functions_)
        f.inputs_checked = false;
}

// All that function `f` reads beside the time.
std::vector<double> CvodeSimulator::Impl::HeldClock::inputs_of(const Function &f) const {
    if (sens_ != nullptr)
        impl_.restore_nominal_params(*sens_);
    std::vector<double> inputs;
    for (const int p : f.reads->parameters)
        inputs.push_back(impl_.model.parameters()[static_cast<std::size_t>(p)].value);
    if (f.root != nullptr) {
        inputs.push_back(f.root->lo);
        inputs.push_back(f.root->hi);
    } else {
        inputs.push_back(roots_.is_dormant(f.event->event_idx) ? 1.0 : 0.0);
        inputs.push_back(roots_.is_held_at_the_start(f.event->event_idx) ? 1.0 : 0.0);
    }
    return inputs;
}

bool CvodeSimulator::Impl::HeldClock::still_good(Function &f, double a, double side) {
    if (f.cells == 0 || side == 0.0 || side != f.side || (f.found && f.found->t <= a))
        return false;
    if (f.inputs_checked)
        return true;
    f.inputs_checked = !f.reads->full && f.reads->species.empty() && f.reads->observables.empty() &&
                       f.inputs == inputs_of(f);
    return f.inputs_checked;
}

void CvodeSimulator::Impl::HeldClock::begin(Function &f, double a, double side) {
    f.side = side;
    f.inputs = inputs_of(f);
    f.inputs_checked = true;
    f.until = a;
    f.cells = held::kHeldClockParts;
    f.found.reset();
}

double CvodeSimulator::Impl::HeldClock::read(const Function &f, double t) {
    const double *x = N_VGetArrayPointer(solver_.y);
    if (f.reads->full) {
        roots_.refresh(impl_.model, t, x);
    } else {
        auto &species = const_cast<std::vector<Species> &>(impl_.model.species());
        for (const int i : f.reads->species)
            species[static_cast<std::size_t>(i)].concentration = x[i];
        impl_.model.evaluate_read_plan(t, x, *f.reads, /*with_deferred=*/false);
    }
    if (f.event != nullptr)
        return roots_.event_value(*f.event, impl_.model, t);
    const double u = impl_.model.evaluator().evaluate(f.root->residual_id);
    if (f.boundary == 0)
        return u;
    return f.boundary < 0 ? (std::isfinite(f.root->lo) ? u - f.root->lo : 1.0)
                          : (std::isfinite(f.root->hi) ? f.root->hi - u : 1.0);
}

held::ClockSearch CvodeSimulator::Impl::HeldClock::search(int j, const Function &f, double side,
                                                          double narrowest) {
    if (sens_ != nullptr)
        impl_.restore_nominal_params(*sens_);
    return held::ClockSearch([this, &f](double t) { return read(f, t); },
                             [this, j, side](double g) { return is_off(j, side, g); }, narrowest);
}

// The next look at `f`: to `b` at least, and twice as far as the last where that is farther. A
// step can be longer than what is left of the run, and what is past the run's end is nothing to it.
void CvodeSimulator::Impl::HeldClock::look_on(int j, Function &f, double b, double narrowest) {
    const double to = std::min(t_end_, std::max(b, f.until + static_cast<double>(f.cells) * cell_));
    const double cells =
        std::max(static_cast<double>(held::kHeldClockParts), std::ceil((to - f.until) / cell_));
    held::ClockSearch searched = search(j, f, f.side, narrowest);
    const std::vector<double> t = held::clock_places(f.until, to, static_cast<std::size_t>(cells));
    std::vector<double> g(t.size());
    std::transform(t.begin(), t.end(), g.begin(), [&](double at) { return read(f, at); });
    f.found = searched.first(t, g);
    f.until = to;
    f.cells *= 2;
}

std::optional<CvodeSimulator::Impl::HeldClock::Crossing>
CvodeSimulator::Impl::HeldClock::first(int j, double a, double b, double side, double narrowest) {
    Function &f = functions_[static_cast<std::size_t>(j)];
    if (!still_good(f, a, side))
        begin(f, a, side);
    while (!f.found && f.until < std::min(b, t_end_))
        look_on(j, f, b, narrowest);
    return f.found && f.found->t <= b ? f.found : std::nullopt;
}

std::optional<CvodeSimulator::Impl::HeldClock::Crossing>
CvodeSimulator::Impl::HeldClock::between(int j, double a, double g_a, double b, double g_b,
                                         double side, double narrowest) {
    return search(j, functions_[static_cast<std::size_t>(j)], side, narrowest)
        .first({a, b}, {g_a, g_b});
}

} // namespace bngsim
