// The held engine's event runtime. See held_events.hpp.

#include "held_events.hpp"

#include "held_slides.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace bngsim {

CvodeSimulator::Impl::HeldEventRuntime::HeldEventRuntime(Impl &impl, const HeldSolver &solver,
                                                         const HeldPlan &plan,
                                                         const SolverOptions &opts, double t_start,
                                                         double t_end, bool with_columns)
    : impl_(impl), t_start_(t_start),
      run_(solver.data, held::SolverSteps{solver.mem, solver.ctx, &impl.closed_segments.steps},
           plan, opts.event_seed, t_start, t_end, solver.tolerances(), with_columns) {}

void CvodeSimulator::Impl::HeldEventRuntime::attach_roots(HeldRootRuntime *roots) {
    run_.roots.runtime = roots;
    run_.resting.attach(roots,
                        [this](const std::string &text) { return impl_.compile_held_expr(text); });
    if (roots != nullptr) {
        roots->event_dormant = &run_.repeats.those_asleep();
        roots->sides = &run_.sides;
        run_.sides.attach(roots);
        run_.triggers.attach(roots);
    }
}

void CvodeSimulator::Impl::HeldEventRuntime::go_on_from(double t, const double *x) {
    if (run_.roots.runtime == nullptr)
        return;
    held::EventResiduals here(run_.model, run_.roots, run_.tolerances, /*root_tol=*/0.0, t, x);
    bool is_read = false;
    for (const HeldRootRuntime::EventRootEntry &root : run_.roots.runtime->event_roots) {
        const int ei = root.event_idx;
        if (std::exchange(run_.unsettled[static_cast<std::size_t>(ei)], 0) == 0 &&
            !run_.sides.has(ei))
            continue;
        if (!std::exchange(is_read, true))
            run_.model.at(t, x);
        if (run_.repeats.asleep(ei))
            run_.sides.let_go_of(ei);
        else
            run_.sides.settle(ei, run_.triggers.holds(ei), here);
    }
    sync_event_roots();
}

bool CvodeSimulator::Impl::HeldEventRuntime::init_at_start(double t0, const double *x,
                                                           std::vector<int> &t0_firing) {
    const NetworkModel::EventCarry *carry = impl_.model.event_carry_for(t0, run_.model.n_events);
    const HeldClocksCarried &clocks = impl_.held_clocks_carried;
    run_.resting.begin(t0, x);
    if (carry != nullptr && carry->t == clocks.t) {
        run_.solver.before = clocks.steps;
        run_.triggers.carry_on(clocks.rate_at_crossing, clocks.state);
        run_.repeats.carry_on(clocks.largest, clocks.off, clocks.state, x);
        if (std::equal(clocks.state.begin(), clocks.state.end(), x))
            run_.resting.take_over(clocks.arrived, clocks.fell, t0, x);
    }
    if (carry != nullptr)
        for (const auto &ce : carry->pending)
            if (ce.event_idx >= 0 && ce.event_idx < run_.model.n_events)
                run_.pending.add({ce.event_idx, ce.apply_time, ce.frozen_values});
    if (carry != nullptr && run_.roots.runtime != nullptr) {
        // A run that ended at a crossing left the state on the threshold.
        run_.model.at(t0, x);
        held::EventResiduals here(run_.model, run_.roots, run_.tolerances, /*root_tol=*/0.0, t0, x);
        run_.sides.take_over(carry->sides, here);
    }
    t0_firing = run_.triggers.start(t0, x, carry);
    run_.pending.drop_lapsed(run_.model, run_.triggers);
    return !t0_firing.empty() || t0 >= earliest_pending();
}

void CvodeSimulator::Impl::HeldEventRuntime::finish_at_start(double t0, const double *x,
                                                             bool t0_fired) {
    if (t0_fired) {
        run_.triggers.read_after_start(t0, x);
        run_.pending.drop_lapsed(run_.model, run_.triggers);
    }
    run_.triggers.hold_those_on_a_threshold(t0, x);
    run_.resting.have_read(t0, x);
}

void CvodeSimulator::Impl::HeldEventRuntime::on_advance(double t_now, const double *x,
                                                        bool at_output) {
    if (run_.roots.runtime != nullptr && run_.roots.runtime->slides != nullptr)
        run_.roots.runtime->slides->triggers().go_on_to(t_now, x);
    if (run_.triggers.leave_touches(t_now))
        run_.pending.drop_lapsed(run_.model, run_.triggers);
    if (at_output)
        look(t_now, x);
    else
        run_.resting.come_to_instant(t_now, x, [this](int ei) { return now_of(ei); });
    if (at_output && run_.repeats.wake(x))
        sync_event_roots();
}

void CvodeSimulator::Impl::HeldEventRuntime::look(double t, const double *x) {
    run_.resting.look(t, x, [this](int ei) { return now_of(ei); });
}

held::EventNow CvodeSimulator::Impl::HeldEventRuntime::now_of(int ei) const {
    return {!run_.triggers.scheduled(ei) && !run_.repeats.asleep(ei), run_.triggers.holds(ei),
            !run_.model.event(ei).persistent && run_.pending.has(ei)};
}

void CvodeSimulator::Impl::HeldEventRuntime::publish_carry(double final_t) {
    NetworkModel::EventCarry carry;
    carry.valid = true;
    carry.t = final_t;
    const std::vector<bool> &held = run_.triggers.held();
    carry.trigger.assign(held.begin(), held.end());
    for (held::PendingEvent &pe : run_.pending.all())
        carry.pending.push_back({pe.event_idx, pe.apply_time, std::move(pe.frozen_values)});
    if (run_.roots.runtime != nullptr && run_.roots.runtime->slides != nullptr)
        run_.roots.runtime->slides->leave_to_the_next(carry);
    run_.sides.leave_to_the_next(carry.sides);
    const bool continued = impl_.model.event_carry_for(t_start_, run_.model.n_events) != nullptr;
    impl_.model.publish_event_carry(std::move(carry), continued);
    std::vector<double> state(static_cast<std::size_t>(run_.model.ns));
    impl_.model.get_state_into(state.data());
    impl_.held_clocks_carried = {final_t,
                                 run_.solver.taken(),
                                 run_.triggers.rates_at_crossing(),
                                 std::move(state),
                                 run_.repeats.largest(),
                                 run_.repeats.off(),
                                 run_.resting.arrived(),
                                 run_.resting.fell()};
}

} // namespace bngsim
