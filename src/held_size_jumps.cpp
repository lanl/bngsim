// The events that make a compartment's size jump. See held_size_jumps.hpp.

#include "held_size_jumps.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bngsim::held {

namespace {

bool share_one(const std::vector<int> &a, const std::vector<int> &b) {
    return std::any_of(a.begin(), a.end(),
                       [&](int s) { return std::find(b.begin(), b.end(), s) != b.end(); });
}

// The jumps in `queue` by the compartment they resize, in its order.
struct JumpsOf {
    std::string compartment;
    std::vector<std::size_t> places;
};
std::vector<JumpsOf> by_compartment(const EventModel &model, const std::vector<Execution> &queue) {
    std::vector<JumpsOf> out;
    for (std::size_t k = 0; k < queue.size(); ++k) {
        const std::string &comp = model.event(queue[k].event_idx).size_jump_compartment;
        if (queue[k].done || queue[k].from_delay || comp.empty())
            continue;
        const auto at = std::find_if(out.begin(), out.end(),
                                     [&](const JumpsOf &one) { return one.compartment == comp; });
        if (at == out.end())
            out.push_back({comp, {k}});
        else
            at->places.push_back(k);
    }
    return out;
}

// The size that expression `size_expr` reads just before (t, x), where the model is: where each of
// the `batch` jumps of a compartment has yet to happen and no other of its `jumps` has; nan where
// no time tried is so.
double size_before(EventModel &model, Triggers &triggers, const SolverSteps &solver, int size_expr,
                   const std::vector<int> &jumps, const std::vector<int> &batch, double t,
                   const std::vector<double> &x) {
    std::vector<char> now(jumps.size(), 0);
    for (std::size_t j = 0; j < jumps.size(); ++j)
        now[j] = triggers.read(jumps[j], t);
    const std::vector<double> f = model.flows(t, x.data());
    double delta = smallest_probe(t, solver.last_step());
    std::vector<double> before(x.size(), 0.0);
    for (int attempt = 0; attempt < 40; ++attempt, delta *= 2.0) {
        const double tb = t - delta;
        for (std::size_t si = 0; si < x.size(); ++si)
            before[si] = x[si] - delta * f[si];
        model.at(tb, before.data());
        std::size_t changed = 0;
        bool none_yet = true;
        for (std::size_t j = 0; j < jumps.size(); ++j) {
            const bool was = triggers.read(jumps[j], tb);
            changed += was != (now[j] != 0) ? 1 : 0;
            if (was && std::find(batch.begin(), batch.end(), jumps[j]) != batch.end())
                none_yet = false;
        }
        if (none_yet && changed == 2 * batch.size()) {
            const double size = model.eval.evaluate(size_expr);
            if (!std::isnan(size))
                return size;
        } else if (changed > 2 * batch.size()) {
            break;
        }
    }
    return std::numeric_limits<double>::quiet_NaN();
}

} // namespace

SizeJumps::SizeJumps(const EventModel &model) {
    const auto n = static_cast<std::size_t>(model.n_events);
    std::vector<std::vector<int>> writes(n);
    std::vector<std::vector<int>> rescales(n);
    for (int ei = 0; ei < model.n_events; ++ei) {
        if (!model.resizes(ei))
            continue;
        any_ = true;
        const Event &ev = model.event(ei);
        for (std::size_t a = 0; a < ev.assignments.size(); ++a)
            (is_resize_rescale(ev, a) ? rescales : writes)[static_cast<std::size_t>(ei)].push_back(
                ev.assignments[a].first);
        any_follow_ = any_follow_ || !rescales[static_cast<std::size_t>(ei)].empty();
    }
    if (!any_follow_)
        return;
    follows_.assign(n, {});
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = 0; b < n; ++b)
            if (a != b && share_one(rescales[a], writes[b]))
                follows_[a].push_back(static_cast<int>(b));
}

bool SizeJumps::follows(int a, int b) const {
    if (!any_follow_ || a < 0 || static_cast<std::size_t>(a) >= follows_.size())
        return false;
    const auto &into = follows_[static_cast<std::size_t>(a)];
    return std::find(into.begin(), into.end(), b) != into.end();
}

std::vector<char> SizeJumps::waiting(const EventModel &model,
                                     const std::vector<Execution> &queue) const {
    std::vector<char> waits(queue.size(), 0);
    bool any_free = false;
    for (std::size_t k = 0; k < queue.size(); ++k) {
        if (queue[k].done || !model.resizes(queue[k].event_idx))
            continue;
        for (std::size_t m = 0; m < queue.size() && waits[k] == 0; ++m)
            if (m != k && !queue[m].done && follows(queue[k].event_idx, queue[m].event_idx))
                waits[k] = 1;
        any_free = any_free || waits[k] == 0;
    }
    if (!any_free)
        waits.clear();
    return waits;
}

void rescale_once_each(EventModel &model, Triggers &triggers, const SolverSteps &solver, double t,
                       const double *x, bool with_columns, std::vector<Execution> &queue) {
    for (const auto &[comp, places] : by_compartment(model, queue)) {
        Execution &first = queue[places.front()];
        const Event &ev = model.event(first.event_idx);
        if (places.size() < 2 || ev.size_jump_before_expr < 0 ||
            first.values.size() != ev.assignments.size())
            continue;
        const std::string count = std::to_string(places.size());
        std::vector<int> jumps;
        for (int ei = 0; ei < model.n_events; ++ei)
            if (model.event(ei).size_jump_compartment == comp)
                jumps.push_back(ei);
        std::vector<int> batch;
        for (const std::size_t k : places)
            batch.push_back(queue[k].event_idx);
        const std::vector<double> x_now(x, x + model.ns);
        model.at(t, x);
        const double now = model.eval.evaluate(ev.size_jump_before_expr);
        const double before =
            size_before(model, triggers, solver, ev.size_jump_before_expr, jumps, batch, t, x_now);
        model.at(t, x);
        if (!std::isfinite(now) || now == 0.0) {
            throw std::runtime_error(
                "the size of compartment '" + comp + "' jumps " + count +
                " times at t=" + diag_number(t) +
                ", and its size before the first of those jumps reads " + diag_number(now) +
                " there, which bngsim cannot rescale its concentrations by once for the "
                "whole instant. Give the jumps times apart.");
        }
        if (std::isnan(before)) {
            throw std::runtime_error(
                "the size of compartment '" + comp + "' jumps " + count +
                " times at t=" + diag_number(t) +
                ", and bngsim could not read it just before that instant, where each of "
                "those jumps has yet to happen and no other has, to rescale its "
                "concentrations once by the whole instant. Give the jumps times apart.");
        }
        const bool moved =
            std::fabs(before - now) > 1e-9 * std::max(std::fabs(before), std::fabs(now));
        const double scale = moved ? before / now : 1.0;
        if (scale != 1.0 && with_columns) {
            throw SensitivityUnsupported(
                "Forward sensitivity (held engine): at t=" + diag_number(t) +
                " the size of compartment '" + comp + "' jumps " + count +
                " times in one held batch, and its concentrations are rescaled once by the "
                "whole instant. The derivative of that rescale is not implemented. "
                "The trajectory itself is unaffected; run without sensitivities, or give "
                "the jumps times apart.");
        }
        for (std::size_t a = 0; a < ev.assignments.size(); ++a)
            if (!is_resize_rescale(ev, a))
                first.values[a] *= scale;
        for (std::size_t m = 1; m < places.size(); ++m)
            queue[places[m]].stood_down = true;
    }
}

void write_values(EventModel &model, int ei, std::vector<double> &nv, double t, double *x,
                  const std::function<void(int)> &on_after_fire) {
    const Event &ev = model.event(ei);
    const auto &assigned = ev.assignments;
    auto &species = const_cast<std::vector<Species> &>(model.model.species());
    const auto write = [&](std::size_t a, double v) {
        x[assigned[a].first] = v;
        species[static_cast<std::size_t>(assigned[a].first)].concentration = v;
    };
    // The amount of each species rescaled, by the size before.
    std::vector<std::pair<std::size_t, double>> amounts;
    for (std::size_t a = 0; a < assigned.size(); ++a) {
        if (!is_resize_rescale(ev, a))
            continue;
        const int b = ev.assignment_rescale_base[a];
        const double base = b >= 0 ? nv[static_cast<std::size_t>(b)] : x[assigned[a].first];
        amounts.emplace_back(a, base * model.eval.evaluate(ev.assignment_rescale_size_expr[a]));
    }
    for (std::size_t a = 0; a < assigned.size(); ++a)
        if (!is_resize_rescale(ev, a))
            write(a, nv[a]);
    if (amounts.empty())
        return;
    const auto refresh_for_size = [&]() {
        model.model.update_observables(x);
        model.model.evaluate_functions(t);
        if (on_after_fire) {
            on_after_fire(ei);
            model.model.update_observables(x);
            model.model.evaluate_functions(t);
        }
    };
    refresh_for_size();
    const auto *exprtk = dynamic_cast<const ExprTkEvaluator *>(&model.eval);
    int size_read = -1;
    for (const auto &[a, amount] : amounts) {
        const int size_expr = ev.assignment_rescale_size_expr[a];
        if (size_read >= 0 && size_expr != size_read &&
            (exprtk == nullptr ||
             exprtk->preprocessed_expr(size_expr) != exprtk->preprocessed_expr(size_read)))
            refresh_for_size();
        size_read = size_expr;
        const double size = model.eval.evaluate(size_expr);
        if (amount != 0.0 && !(std::isfinite(size) && size != 0.0)) {
            throw std::runtime_error(
                "event '" + (ev.id.empty() ? std::string("?") : ev.id) +
                "' at t=" + diag_number(t) + " resizes a compartment to " + diag_number(size) +
                " while a species in it holds a nonzero amount, whose concentration is "
                "then undefined");
        }
        nv[a] = amount == 0.0 ? 0.0 : amount / size;
        write(a, nv[a]);
    }
}

} // namespace bngsim::held
