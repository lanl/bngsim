// The events that fire at one instant of a held run. See held_firing.hpp.

#include "held_firing.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bngsim::held {

namespace {

// How much of itself a value moves by where the state moves by a rounding error, at most: less than
// a run's own error. One that moves by more steps there.
constexpr double kNoStep = 1e-10;

// Each event's crossing at the instant its trigger is read at, or a rounding error after it, or
// none.
std::vector<const HeldEventStop *> by_event(const std::vector<HeldEventStop> &stops,
                                            const Triggers &triggers, int n_events) {
    std::vector<const HeldEventStop *> out(static_cast<std::size_t>(n_events), nullptr);
    for (const HeldEventStop &st : stops) {
        if (st.event_idx < 0 || st.event_idx >= n_events)
            continue;
        auto &slot = out[static_cast<std::size_t>(st.event_idx)];
        if (!st.to_come || (slot == nullptr && triggers.scheduled(st.event_idx)))
            slot = &st;
    }
    return out;
}

std::vector<int> directions(const std::vector<RootHit> &hits, int n_events) {
    std::vector<int> out(static_cast<std::size_t>(n_events), 0);
    for (const RootHit &h : hits)
        if (h.event_idx >= 0 && h.event_idx < n_events)
            out[static_cast<std::size_t>(h.event_idx)] = h.direction;
    return out;
}

} // namespace

Firing::Firing(EventRun &run, const EventInstant &at)
    : run_(run), m_(run.model), triggers_(run.triggers), at_(at), t_(at.t), x_(at.x),
      stop_of_(by_event(at.stops, run.triggers, run.model.n_events)),
      hit_of_(directions(at.hits, run.model.n_events)),
      residuals_(run.model, run.roots, run.tolerances, at.root_tol, at.t, at.x),
      written_(static_cast<std::size_t>(run.model.ns), 0),
      moved_by_(static_cast<std::size_t>(run.model.ns), 0.0) {}

bool Firing::fire() {
    if (at_.records != nullptr)
        at_.records->clear();
    const std::vector<double> x_before(x_, x_ + m_.ns);
    m_.at(t_, x_);
    m_.model.evaluate_deferred_functions();
    run_.sides.begin_read(t_, x_);
    take_sides_of_the_hits();

    const std::vector<int> risers = at_.risers.empty() ? read_triggers() : at_.risers;
    const bool any_due = t_ >= run_.pending.earliest();
    if (risers.empty() && !any_due)
        return false;

    holds_ = triggers_.held();
    if (at_.on_crossing && risers.size() > 1)
        twins_.find(m_, run_.solver, risers, t_, x_);
    queue_the_risers(risers);
    if (any_due)
        queue_those_due();
    while (step())
        ;
    settle_the_triggers();
    note_those_that_turned_off();
    if (wrote_ && !risers.empty())
        run_.repeats.note(t_, x_before, x_, risers, at_.root_tol);
    return wrote_;
}

// Tells the guard which events have turned their own trigger false, and where they put what it
// reads. One the schedule places by a clock is one only where that is its threshold again: each
// other crossing of it is a stop of the run.
void Firing::note_those_that_turned_off() {
    // Where one has fired alone, its trigger still reads what execute() found.
    const bool alone = at_.fired.size() == 1;
    if (!alone && !turned_off_.empty())
        m_.at(t_, x_);
    for (const int ei : at_.fired) {
        std::vector<std::pair<int, double>> set;
        const bool off = std::find(turned_off_.begin(), turned_off_.end(), ei) != turned_off_.end();
        if (off &&
            (!triggers_.scheduled(ei) || triggers_.put_back_by_itself(ei) ||
             !triggers_.reads_a_moving_species(ei)) &&
            (alone || !m_.trigger_as_written(ei)))
            for (const int sp : triggers_.reads_of_its_own(ei))
                set.emplace_back(sp, x_[static_cast<std::size_t>(sp)]);
        run_.repeats.turned_itself_off(ei, t_, std::move(set));
    }
}

// ─── Which turn true ────────────────────────────────────────────────────────

// An event whose root was hit right on its threshold (a strict `>` or a `>=` crossing) goes to the
// side the flows take the state to. Where the trigger reads that side already there is none to
// take.
void Firing::take_sides_of_the_hits() {
    for (int ei = 0; ei < m_.n_events; ++ei) {
        const int direction = hit_of_[static_cast<std::size_t>(ei)];
        const bool rises = direction > 0;
        if (direction == 0 || triggers_.holds(ei) == rises)
            continue;
        run_.sides.keep_against_the_flow(ei, residuals_);
        if (triggers_.read(ei, t_) != rises)
            run_.sides.take_at_a_hit(ei, rises, residuals_);
    }
}

// Reads the triggers, and returns those that turn true.
std::vector<int> Firing::read_triggers() {
    std::vector<int> risers;
    bool any_lapsed = false;
    run_.resting.will_read(t_, x_);
    for (int ei = 0; ei < m_.n_events; ++ei) {
        if (triggers_.read_later_than(ei, t_))
            continue;
        const HeldEventStop *stop = stop_of_[static_cast<std::size_t>(ei)];
        bool now = false;
        if (triggers_.scheduled(ei) && (stop == nullptr || stop->to_come))
            // The schedule has each of its crossings, and one a rounding error off may be here.
            now = triggers_.holds(ei) || (stop != nullptr && triggers_.read(ei, t_));
        else
            now = stop != nullptr && !stop->reads_state
                      ? read_at_its_stop(ei, *stop)
                      : read(ei, triggers_.holds(ei), hit_of_[static_cast<std::size_t>(ei)] != 0);
        const bool rises = now && !triggers_.holds(ei);
        refuse_a_turn_by_rounding(ei, triggers_.holds(ei), now);
        if (rises && stop != nullptr && stop->touch)
            triggers_.take_touch(ei, t_);
        if (rises && !run_.repeats.asleep(ei)) {
            triggers_.refuse_flat_start(ei, t_);
            risers.push_back(ei);
        }
        any_lapsed = any_lapsed || (!now && !m_.event(ei).persistent);
        if (now != triggers_.holds(ei))
            run_.unsettled[static_cast<std::size_t>(ei)] = 1;
        triggers_.set(ei, now, t_);
    }
    run_.resting.have_read(t_, x_);
    if (any_lapsed)
        run_.pending.drop_lapsed(m_, triggers_);
    return risers;
}

void Firing::refuse_a_turn_by_rounding(int ei, bool was, bool now) {
    if (!run_.resting.any() || triggers_.scheduled(ei) || run_.repeats.asleep(ei))
        return;
    const bool waits = !m_.event(ei).persistent &&
                       (run_.pending.has(ei) ||
                        std::any_of(queue_.begin(), queue_.end(), [&](const Execution &one) {
                            return !one.done && one.event_idx == ei;
                        }));
    run_.resting.refuse_a_turn(ei, was, now, waits, t_, x_);
}

void Firing::refuse_an_equality_no_double_meets(int ei) const {
    throw std::runtime_error(
        "The trigger of event '" + m_.name(ei) +
        "' is an equality whose two sides are never equal in double arithmetic near t=" +
        diag_number(t_) +
        ": where they pass each other there, they differ by a rounding on every double, so the "
        "trigger does not turn true and the event does not fire. Write the instant itself on one "
        "side (time == 2.3 rather than time - 1 == 1.3), or use an ordering (>=).");
}

// Trigger `ei` at its own `stop`, which the schedule has whole.
bool Firing::read_at_its_stop(int ei, const HeldEventStop &stop) {
    if (stop.touch) {
        if (triggers_.on_the_same_touch(ei, t_))
            return triggers_.holds(ei);
        const bool holds = stop.fires_after || triggers_.read(ei, t_);
        if (stop.never_holds && !holds)
            refuse_an_equality_no_double_meets(ei);
        return holds;
    }
    if (triggers_.reads_a_moving_species(ei))
        triggers_.note_rates_at_crossing(ei, residuals_.flows());
    if (stop.stays)
        return triggers_.holds(ei); // true where a clock a rounding error past it turned it already
    if (stop.fires_after)
        triggers_.rise_in_the_instant(ei, t_);
    return stop.fires_after;
}

// Trigger `ei`, which holds `held`, read off the state. An equality is true where its root was
// `hit`.
bool Firing::read(int ei, bool held, bool hit) {
    const HeldEventStop *stop = stop_of_[static_cast<std::size_t>(ei)];
    if (stop != nullptr && stop->reads_state && stop->strict && !stop->touch)
        return triggers_.kept(ei, triggers_.read_just_past(ei, t_, x_), held);
    if (run_.sides.was_hit(ei))
        return m_.trigger(ei);
    const EventRoots::Entry *root = run_.roots.of(ei);
    if (hit && !held && root != nullptr && root->is_equality)
        return true;
    return triggers_.kept(ei, triggers_.read(ei, t_), held);
}

// ─── The queue ──────────────────────────────────────────────────────────────

std::optional<std::size_t> Firing::last_record() const {
    if (at_.records == nullptr || at_.records->empty())
        return std::nullopt;
    return at_.records->size() - 1;
}

// The delay `d` of event `ei`.
double Firing::delay_of(int ei, double d) const {
    const double tol = 1e-9 * std::max(1.0, std::fabs(t_));
    if (!std::isfinite(d) || d < -tol)
        throw std::runtime_error("event '" + m_.name(ei) + "' fired at t=" + diag_number(t_) +
                                 " with delay " + diag_number(d) +
                                 "; an event delay must be a finite, non-negative number");
    return d < 0.0 ? 0.0 : d;
}

// Event `ei`, triggered where the model is.
Execution Firing::execution(int ei, std::optional<std::size_t> armed_by, bool is_cascade) {
    Execution one;
    one.event_idx = ei;
    one.armed_by = armed_by;
    one.is_cascade = is_cascade;
    const HeldEventStop *stop = stop_of_[static_cast<std::size_t>(ei)];
    one.hair_past = (is_cascade && writer_hair_past_) ||
                    (stop != nullptr && (stop->moved_from_crossing || stop->past_timer));
    const Event &ev = m_.event(ei);
    one.values = as_it_turned(where_it_turned(one), [&](const double *x) {
        if (at_.records != nullptr) {
            one.x_at_trigger.assign(x, x + m_.ns);
            one.read_after = last_record();
            one.b_at_trigger = branches_to_differentiate();
        }
        std::vector<double> values;
        if (ev.use_values_from_trigger_time)
            for (const auto &assigned : ev.assignments)
                values.push_back(m_.eval.evaluate(assigned.second));
        values.push_back(ev.delay_expr_idx >= 0 ? m_.eval.evaluate(ev.delay_expr_idx) : ev.delay);
        return values;
    });
    one.delay = delay_of(ei, one.values.back());
    one.values.pop_back();
    if (run_.jumps.any_follow() && m_.resizes(ei) && ev.use_values_from_trigger_time)
        for (const auto &assigned : ev.assignments)
            one.bases.push_back(x_[assigned.first]);
    if (run_.resting.any()) {
        run_.resting.refuse_delay(ei, t_, x_);
        if (ev.use_values_from_trigger_time)
            refuse_values_by_rounding(one);
    }
    return one;
}

void Firing::refuse_values_by_rounding(const Execution &one) {
    const Event &ev = m_.event(one.event_idx);
    std::vector<std::size_t> which;
    for (std::size_t a = 0; a < ev.assignments.size(); ++a)
        if (!is_resize_rescale(ev, a) &&
            !(a < ev.assignment_ode_only.size() && ev.assignment_ode_only[a]))
            which.push_back(a);
    run_.resting.refuse_values(one.event_idx, which, t_, x_);
}

void Firing::queue_the_risers(const std::vector<int> &risers) {
    const bool jumps =
        std::any_of(risers.begin(), risers.end(), [&](int ei) { return m_.resizes(ei); });
    for (const int ei : risers) {
        if (twins_.waits(ei))
            continue;
        if (jumps && !m_.resizes(ei)) {
            Execution one;
            one.event_idx = ei;
            one.awaits_jumps = true;
            queue_.push_back(std::move(one));
        } else {
            queue_.push_back(execution(ei));
        }
    }
    if (jumps)
        rescale_once_each(m_, triggers_, run_.solver, t_, x_, run_.with_columns, queue_);
}

void Firing::queue_those_due() {
    for (PendingEvent &pe : run_.pending.take_due(t_)) {
        Execution one;
        one.event_idx = pe.event_idx;
        one.values = std::move(pe.frozen_values);
        one.from_delay = true;
        queue_.push_back(std::move(one));
    }
}

// The strict twins that still wait, once nothing else is left: whether there are any.
bool Firing::queue_the_strict_twins() {
    bool any = false;
    for (const auto &[ei, twin] : twins_.pairs()) {
        if (!twins_.waits(ei) || !holds_[static_cast<std::size_t>(ei)])
            continue;
        twins_.let_go(ei);
        if (run_.with_columns && last_record().has_value())
            refuse_a_second_jump(ei, twin);
        // Its jump follows those of the events that have executed.
        const std::optional<std::size_t> after = last_record();
        queue_.push_back(execution(ei, after, /*is_cascade=*/after.has_value()));
        any = true;
    }
    twins_.clear();
    return any;
}

// Refuses the columns where the `strict` event reads or writes what an event of this instant wrote.
void Firing::refuse_a_second_jump(int strict, int twin) {
    std::vector<char> wrote(static_cast<std::size_t>(m_.ns), 0);
    for (const HeldEventFireInfo &fr : *at_.records)
        for (const auto &assigned : m_.event(fr.event_idx).assignments)
            if (assigned.first >= 0 && assigned.first < m_.ns)
                wrote[static_cast<std::size_t>(assigned.first)] = 1;
    const auto written = [&](int sp) {
        return sp >= 0 && sp < m_.ns && wrote[static_cast<std::size_t>(sp)] != 0;
    };
    const auto reads = [&](int expr) {
        std::vector<int> species;
        m_.model.expression_support(expr, &species, nullptr);
        return std::any_of(species.begin(), species.end(), written);
    };
    const Event &ev = m_.event(strict);
    bool touches = false;
    for (std::size_t a = 0; a < ev.assignments.size() && !touches; ++a)
        touches = written(ev.assignments[a].first) || reads(ev.assignments[a].second) ||
                  (is_resize_rescale(ev, a) && reads(ev.assignment_rescale_size_expr[a]));
    if (!touches)
        return;
    throw SensitivityUnsupported(
        "Forward sensitivity (held engine): strict event '" + m_.name(strict) +
        "' and non-strict twin '" + m_.name(twin) +
        "' on the same residual turn true together on its crossing at t=" + diag_number(t_) +
        ". The run triggers '" + m_.name(strict) +
        "' only once events of that instant have executed, and '" + m_.name(strict) +
        "' reads or writes a species they wrote: a second state jump at "
        "the same instant, which bngsim has no sensitivity jump to compose "
        "with the first. Separate the thresholds, or drop sensitivities "
        "for this run.");
}

void Firing::take_values_after_the_jumps() {
    for (Execution &one : queue_)
        if (!one.done && one.awaits_jumps)
            one = execution(one.event_idx, one.armed_by, one.is_cascade);
}

// ─── One of them ────────────────────────────────────────────────────────────

// Takes the next event of the queue. Whether there was one, or the strict twins have joined it.
bool Firing::step() {
    if (queue_.size() > 256)
        queue_.erase(std::remove_if(queue_.begin(), queue_.end(),
                                    [](const Execution &one) { return one.done; }),
                     queue_.end());
    const bool a_jump_is_left =
        run_.jumps.any() && std::any_of(queue_.begin(), queue_.end(), [&](const Execution &one) {
            return !one.done && m_.resizes(one.event_idx);
        });
    if (run_.jumps.any() && !a_jump_is_left)
        take_values_after_the_jumps();
    std::vector<std::size_t> equals = next_in_order(a_jump_is_left);
    if (equals.empty())
        return queue_the_strict_twins();
    Execution &place = queue_[draw(std::move(equals))];
    const Execution one = std::exchange(place, Execution{});
    place.done = true;
    if (++taken_ > CASCADE_LIMIT) {
        throw std::runtime_error(
            "Event cascade exceeded CASCADE_LIMIT at t=" + std::to_string(t_) +
            " (same-instant events appear to arm each other in an algebraic loop).");
    }
    if (one.stood_down || lapsed(one))
        return true;
    if (one.delay > 0.0)
        postpone(one);
    else
        execute(one);
    return true;
}

std::vector<double>
Firing::as_it_turned(const std::vector<double> &x,
                     const std::function<std::vector<double>(const double *)> &read) {
    if (x.empty())
        return read(x_);
    const std::mt19937_64 draws = run_.draws;
    std::vector<double> here = read(x_);
    run_.draws = draws; // the same draws, for one execution
    m_.at(t_, x.data());
    const std::vector<double> there = read(x.data());
    m_.at(t_, x_);
    for (std::size_t k = 0; k < here.size(); ++k)
        if (!(std::fabs(there[k] - here[k]) <=
              kNoStep * std::max(std::fabs(there[k]), std::fabs(here[k]))))
            here[k] = there[k];
    return here;
}

bool Firing::turns_itself_off_at(std::vector<double> x, const Execution &one) {
    const auto &assigned = m_.event(one.event_idx).assignments;
    const std::mt19937_64 draws = run_.draws;
    m_.at(t_, x.data());
    std::vector<double> values;
    for (const auto &a : assigned)
        values.push_back(m_.eval.evaluate(a.second));
    run_.draws = draws;
    for (std::size_t a = 0; a < values.size(); ++a)
        x[static_cast<std::size_t>(assigned[a].first)] = values[a];
    m_.at(t_, x.data());
    const bool off = !m_.trigger_as_written(one.event_idx);
    m_.at(t_, x_);
    return off;
}

std::vector<double> Firing::where_it_turned(const Execution &one) {
    const auto holds = [&] { return m_.trigger_as_written(one.event_idx); };
    if (one.is_cascade || one.from_delay || !at_.on_crossing || holds())
        return {};
    // How far the crossing's rounding can have left what the trigger reads, in time, and the least
    // that moves it.
    double least = std::numeric_limits<double>::infinity();
    double most = 0.0;
    std::vector<double> f = residuals_.flows();
    m_.at(t_, x_);
    for (std::size_t sp = 0; sp < f.size(); ++sp)
        if (written_[sp] != Triggers::UNTOUCHED || !std::isfinite(f[sp]))
            f[sp] = 0.0;
    for (const int sp : triggers_.reads(one.event_idx)) {
        const double rate = sp >= 0 && sp < m_.ns ? f[static_cast<std::size_t>(sp)] : 0.0;
        if (rate == 0.0)
            continue;
        const double reach = triggers_.clock_reach(x_[sp], rate, t_);
        const double a_double = std::fabs(x_[sp] / rate);
        least = std::min(least, std::numeric_limits<double>::epsilon() *
                                    (a_double > 0.0 ? a_double : reach));
        most = std::max(most, reach);
    }
    std::vector<double> x(f.size());
    bool turned = false;
    for (double dt = least; dt <= most && !turned; dt *= 2.0) {
        for (std::size_t sp = 0; sp < x.size(); ++sp)
            x[sp] = x_[sp] + dt * f[sp];
        m_.at(t_, x.data());
        turned = holds();
    }
    m_.at(t_, x_);
    return turned ? x : std::vector<double>{};
}

double Firing::priority_of(const Execution &one) {
    const Event &ev = m_.event(one.event_idx);
    const double p = ev.priority_expr_idx >= 0
                         ? as_it_turned(where_it_turned(one),
                                        [&](const double *) -> std::vector<double> {
                                            return {m_.eval.evaluate(ev.priority_expr_idx)};
                                        })
                               .front()
                         : static_cast<double>(ev.priority);
    if (std::isnan(p))
        throw std::runtime_error("event '" + ev.id + "' has a priority that is NaN at t=" +
                                 diag_number(t_) + "; an event priority must be a number");
    return p;
}

// Those of the queue with the highest priority. The size jumps come before the other events, and
// of those the ones that follow no other.
std::vector<std::size_t> Firing::next_in_order(bool a_jump_is_left) {
    std::vector<char> waits;
    if (a_jump_is_left && run_.jumps.any_follow())
        waits = run_.jumps.waiting(m_, queue_);
    std::vector<std::size_t> candidates;
    for (std::size_t k = 0; k < queue_.size(); ++k)
        if (!(queue_[k].done || (a_jump_is_left && !m_.resizes(queue_[k].event_idx)) ||
              (!waits.empty() && waits[k] != 0)))
            candidates.push_back(k);
    if (run_.resting.any() && candidates.size() > 1)
        refuse_an_order_by_rounding(candidates);
    std::vector<std::size_t> equals;
    for (const std::size_t k : candidates) {
        const double p = priority_of(queue_[k]);
        if (equals.empty() || p > priority_) {
            priority_ = p;
            equals.assign(1, k);
        } else if (p == priority_) {
            equals.push_back(k);
        }
    }
    return equals;
}

void Firing::refuse_an_order_by_rounding(const std::vector<std::size_t> &candidates) {
    const auto first = [&] {
        std::vector<std::size_t> equals;
        double highest = 0.0;
        for (const std::size_t k : candidates) {
            const Event &ev = m_.event(queue_[k].event_idx);
            const double p = ev.priority_expr_idx >= 0 ? m_.eval.evaluate(ev.priority_expr_idx)
                                                       : static_cast<double>(ev.priority);
            if (equals.empty() || p > highest) {
                highest = p;
                equals.clear();
            }
            if (p == highest)
                equals.push_back(k);
        }
        return equals;
    };
    for (const std::size_t k : candidates)
        if (m_.event(queue_[k].event_idx).priority_expr_idx >= 0)
            run_.resting.refuse_order(first, queue_[k].event_idx, t_, x_);
}

// One of the `equals`, at random. The executions that have waited out a delay count as one, the
// first, and as none beside an event that triggers now where no event has a priority.
std::size_t Firing::draw(std::vector<std::size_t> equals) {
    const bool no_priorities = std::all_of(equals.begin(), equals.end(), [&](std::size_t k) {
        const Event &ev = m_.event(queue_[k].event_idx);
        return ev.priority_expr_idx < 0 && ev.priority == 0;
    });
    const bool one_triggers_now = std::any_of(equals.begin(), equals.end(),
                                              [&](std::size_t k) { return !queue_[k].from_delay; });
    bool a_delayed_is_in = no_priorities && one_triggers_now;
    equals.erase(std::remove_if(equals.begin(), equals.end(),
                                [&](std::size_t k) {
                                    return queue_[k].from_delay &&
                                           std::exchange(a_delayed_is_in, true);
                                }),
                 equals.end());
    if (equals.size() == 1)
        return equals.front();
    std::uniform_int_distribution<std::size_t> pick(0, equals.size() - 1);
    return equals[pick(run_.draws)];
}

// A delayed execution that does not persist is applied only where its trigger still holds. One
// the schedule places is read as off its stops (issue #2383).
bool Firing::lapsed(const Execution &one) {
    const int ei = one.event_idx;
    if (!one.from_delay || m_.event(ei).persistent)
        return false;
    if (run_.resting.any() && !triggers_.scheduled(ei))
        run_.resting.refuse_lapse(ei, t_, x_);
    const bool holds =
        triggers_.scheduled(ei)
            ? triggers_.read_scheduled(ei, t_, x_, holds_[static_cast<std::size_t>(ei)])
            : triggers_.read(ei, t_);
    return !holds;
}

void Firing::postpone(const Execution &one) {
    if (run_.with_columns) {
        throw SensitivityUnsupported(
            "Forward sensitivity (held engine): event '" + m_.name(one.event_idx) +
            "' fired at t=" + diag_number(t_) + " with delay " + diag_number(one.delay) +
            " during a forward-sensitivity run; delayed event sensitivities are not "
            "yet supported on the held engine.");
    }
    const double due = t_ + one.delay;
    if (due > t_) {
        run_.pending.add({one.event_idx, due, one.values});
        return;
    }
    // The delay is less than the time's rounding: it has passed.
    Execution now;
    now.event_idx = one.event_idx;
    now.values = one.values;
    now.from_delay = true;
    now.hair_past = one.hair_past;
    queue_.push_back(std::move(now));
}

// The values event `one` assigns.
std::vector<double> Firing::values_of(const Execution &one) {
    const Event &ev = m_.event(one.event_idx);
    const auto &assigned = ev.assignments;
    std::vector<double> nv(assigned.size());
    for (std::size_t a = 0; a < nv.size(); ++a) {
        const bool read_now =
            one.from_delay && a < ev.assignment_ode_only.size() && ev.assignment_ode_only[a];
        nv[a] =
            one.values.empty() || read_now ? m_.eval.evaluate(assigned[a].second) : one.values[a];
    }
    // A jump of another compartment has rescaled what this one read at its trigger.
    for (std::size_t a = 0; a < one.bases.size(); ++a) {
        const double was = one.bases[a];
        const double now = x_[assigned[a].first];
        if (!is_resize_rescale(ev, a) && now != was && was != 0.0)
            nv[a] = now * (nv[a] / was);
    }
    return nv;
}

void Firing::execute(const Execution &one) {
    const int ei = one.event_idx;
    writer_hair_past_ = one.hair_past;
    if (run_.resting.any() && one.values.empty())
        refuse_values_by_rounding(one);
    std::vector<double> x_before;
    std::vector<double> b_before;
    const std::vector<double> turned = where_it_turned(one);
    std::vector<double> values = as_it_turned(turned, [&](const double *x) {
        if (at_.records != nullptr) {
            x_before.assign(x, x + m_.ns);
            b_before = branches_to_differentiate();
        }
        return values_of(one);
    });
    // Whether it turns its own trigger false. The first to fire, where its trigger reads true,
    // writes what it sets there: the trigger is only read again after it.
    const bool first = at_.fired.empty();
    const bool off =
        !one.from_delay && !triggers_.reads_of_its_own(ei).empty() &&
        ((first && turned.empty()) ||
         turns_itself_off_at(turned.empty() ? std::vector<double>(x_, x_ + m_.ns) : turned, one));
    triggers_.note_those_held(t_);
    triggers_.note_those_off_their_value(ei, t_, holds_);
    note_writes(one, values);
    run_.resting.will_write(t_, x_);
    write_values(m_, ei, values, t_, x_, at_.on_after_fire);
    wrote_ = true;
    at_.fired.push_back(ei);
    if (at_.records != nullptr)
        record(one, values, std::move(x_before), std::move(b_before));

    // The observables, the functions and rateOf, before the triggers are read (G7).
    m_.at(t_, x_);
    if (at_.on_after_fire) {
        at_.on_after_fire(ei);
        m_.at(t_, x_);
    }
    if (off && !(first && m_.trigger_as_written(ei)))
        turned_off_.push_back(ei);
    read_again_after(one);
}

// Notes what `one` is about to do to the species, with the `values` it assigns.
void Firing::note_writes(const Execution &one, const std::vector<double> &values) {
    // A strict trigger fires a hair past its threshold: a clock its event puts back onto it moves
    // by no more than that, and is set there all the same.
    static constexpr double any_distance = std::numeric_limits<double>::infinity();
    const auto &assigned = m_.event(one.event_idx).assignments;
    for (std::size_t a = 0; a < assigned.size(); ++a) {
        const int sp = assigned[a].first;
        if (sp < 0 || sp >= m_.ns)
            continue;
        const auto usp = static_cast<std::size_t>(sp);
        const bool gives_back = triggers_.gives_back(one.event_idx, sp);
        if (gives_back && !one.from_delay && values[a] == x_[sp])
            continue;
        moved_by_[usp] =
            std::max(moved_by_[usp], one.hair_past ? any_distance : std::fabs(values[a] - x_[sp]));
        written_[usp] = gives_back && one.from_delay && !triggers_.holds_on_threshold(one.event_idx)
                            ? Triggers::GIVEN_BACK
                            : Triggers::SET;
    }
}

// The values the slots hold, for the record of a fire: those of a bend the state is on the surface
// of are the run's own. As written, `max(a - b, 0)` and `max(b - a, 0)` are both on at a = b, and
// `if(a > b, a - b, 0)` and `if(a < b, b - a, 0)` both off, which tells what an event reads there
// but not how it moves (#2059).
std::vector<double> Firing::branches_to_differentiate() const {
    if (run_.branches == nullptr)
        return {};
    std::vector<double> held = *run_.branches;
    for (const HeldFlip &fl : run_.bends)
        if (fl.slot >= 0 && static_cast<std::size_t>(fl.slot) < held.size())
            held[static_cast<std::size_t>(fl.slot)] = fl.value;
    return held;
}

// Records the fire of `one`, before which the state was `x` and the slots held `branches`.
void Firing::record(const Execution &one, const std::vector<double> &values, std::vector<double> x,
                    std::vector<double> branches) {
    const Event &ev = m_.event(one.event_idx);
    HeldEventFireInfo info;
    info.event_idx = one.event_idx;
    info.from_trigger_time = ev.use_values_from_trigger_time;
    info.armed_by = one.armed_by;
    info.read_after = one.read_after;
    info.is_cascade = one.is_cascade;
    // A priority worked out from an expression is read again after each fire, and can rise with
    // what one writes: the record holds the order to constant ones.
    if (ev.priority_expr_idx < 0 && ev.priority != 0)
        info.priority = priority_;
    info.x_at_read = info.from_trigger_time ? one.x_at_trigger : std::move(x);
    info.b_at_read = info.from_trigger_time ? one.b_at_trigger : std::move(branches);
    info.values = values;
    at_.records->push_back(std::move(info));
}

// ─── What it changes ────────────────────────────────────────────────────────

// Reads every trigger after `one`: one that turns true is armed at the same instant, and one that
// turns false can call off what waits.
void Firing::read_again_after(const Execution &one) {
    const int fired = one.event_idx;
    residuals_.forget_flows();
    run_.resting.wrote(written_, t_, x_);
    for (int ei = 0; ei < m_.n_events; ++ei) {
        const auto ui = static_cast<std::size_t>(ei);
        if (triggers_.read_later_than(ei, t_))
            continue;
        triggers_.let_go_if_moved(ei, t_);
        const bool written = triggers_.reads_any(ei, written_);
        run_.sides.let_go_if_moved(ei, residuals_, written);
        const bool was = holds_[ui];
        const bool now = reads_after(ei, one);
        const bool rescaled_by_it = m_.resizes(ei) && run_.jumps.follows(fired, ei);
        if (!rescaled_by_it)
            refuse_a_turn_by_rounding(ei, was, now);
        if (now && !was && !run_.repeats.asleep(ei) && !rescaled_by_it)
            arm(ei, m_.resizes(fired) && !m_.resizes(ei));
        else if (!now && was)
            disarm(ei);
        if (twins_.waits(ei) && now != was) {
            twins_.let_go(ei);
        } else if (twins_.waits(ei) && now && twins_.moved(m_, ei)) {
            twins_.let_go(ei);
            arm(ei, m_.resizes(fired));
        }
        holds_[ui] = now;
        if (written || now != was)
            run_.unsettled[ui] = 1;
    }
    run_.resting.have_read(t_, x_);
}

// Trigger `ei` after `one`.
bool Firing::reads_after(int ei, const Execution &one) {
    const auto ui = static_cast<std::size_t>(ei);
    const bool was = holds_[ui];
    if (!triggers_.scheduled(ei))
        return read(ei, was, /*hit=*/false);
    // Its crossings are the schedule's, but where an event wrote its clocks, or off its stops how
    // fast they run. A crossing still to come is lost with the plan that has it.
    const HeldEventStop *stop = stop_of_[ui];
    if (!triggers_.moves_trigger(one.event_idx, ei) ||
        !(triggers_.reads_any(ei, written_) || stop == nullptr || stop->to_come))
        return was;
    const bool itself = ei == one.event_idx && !one.from_delay;
    return triggers_.read_after_write(ei, t_, x_, was, written_, moved_by_, itself);
}

// Queues an event the last fire released: it reads what that one wrote, so its jump follows it.
void Firing::arm(int ei, bool awaits_jumps) {
    if (!awaits_jumps) {
        queue_.push_back(execution(ei, last_record(), /*is_cascade=*/true));
        return;
    }
    Execution one;
    one.event_idx = ei;
    one.awaits_jumps = true;
    one.armed_by = last_record();
    one.is_cascade = true;
    queue_.push_back(std::move(one));
}

// Calls off what event `ei` has waiting, now that its trigger holds no longer.
void Firing::disarm(int ei) {
    const bool persistent = m_.event(ei).persistent;
    for (Execution &one : queue_)
        if (one.event_idx == ei && (one.awaits_jumps || !persistent))
            one.done = true;
    if (!persistent)
        run_.pending.drop_of(ei);
}

// Takes over the triggers as the fires left them. An equality the state passes through is false
// again at once.
void Firing::settle_the_triggers() {
    for (int ei = 0; ei < m_.n_events; ++ei)
        triggers_.set_after_batch(ei, holds_[static_cast<std::size_t>(ei)], t_);
    if (run_.roots.runtime == nullptr)
        return;
    for (const EventRoots::Entry &root : run_.roots.runtime->event_roots) {
        const int ei = root.event_idx;
        if (!root.is_equality || ei < 0 || ei >= m_.n_events || !triggers_.holds(ei) ||
            residuals_.of(ei) != 0.0)
            continue;
        residuals_.forget_flows();
        if (residuals_.drift(ei) != 0.0)
            triggers_.leave_equality(ei);
    }
}

} // namespace bngsim::held
