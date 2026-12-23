// bngsim/src/held_engine.cpp — the held engine's run loop (issues #2052, #2055)
//
// See held_engine.hpp. What it owes, by the contract's numbers
// (docs/development/integrator-contract.md):
//
// * G1: a branch holds between instants and located crossings. The loop sets a
//   slot only at an instant of its plan or at a located root.
// * G2: a time or clock crossing is a stop hit exactly. The integrator never
//   steps past the next stop, and returns on it at the double the plan gives.
// * G3: a state crossing (or D11 (a) time root) is located by the integrator's
//   root finder or D14's step screen, and the run restarts at (t*, x(t*)) with
//   x⁺ = x⁻ to the bit.
// * G4: the run restarts exactly at (t*, x(t*)), on the new branches, and the
//   restart takes its first step. It restarts at a smooth pulse's stop too,
//   where no branch flips, as today's engine does (#1286).
// * G6, D1: a row asked at t reports the solution at t, and a row exactly on
//   an instant the state and columns after it (D1 (a)): the instants at or
//   before a row are applied before the row is recorded. It reads a switch
//   that crosses there as its condition gives it at that instant, which can be
//   the side before (HeldInstant::row_flips, D1 as revised for #2056).
// * G7: the flips of one instant are one batch.
// * G9, D13, D16: a state on its surface (at the start, at a located crossing,
//   or parked when another switch flips) is classified by G9's rule using
//   crossing::side_on_surface (with flow term scales for balanced one-species
//   flows). Coupled switches located together are classified jointly; more than
//   one valid solution without the written branch holding is refused by name
//   (solver.branch_not_unique, D16). A slide is refused by name until #2057.
// * D2 (a): two instants a double apart are two instants, the second applied
//   with no step, so the solver's refusal of a step that short (CVODES'
//   CV_TOO_CLOSE) never reaches the caller. A row within the solver's roundoff
//   of the start or of a restart is owed the same way (#1646).
// * D8: a right-hand side that is not finite on the branches just set is
//   refused by name, never handed to the solver, the columns' as well as the
//   state's. A column whose right-hand side alone is not finite at a restart,
//   while the column and the flows are, starts from it read a small step
//   along the flows, inside the branches (#2377, columns_inside).
// * G5, with the columns: at an instant they jump by crossing::batch_jump,
//   s⁺ = s⁻ + (f⁻ − f⁺)·τ, reading the flows on either side and the plan's τ
//   alone.

#include "held_engine.hpp"

#include "crossing_record.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace bngsim::held {

namespace {

// One place the run stops: an instant of the plan, a smooth-pulse stop, or
// both on one double.
struct Stop {
    double t;
    const HeldInstant *instant;
    bool pulse;
};

std::vector<Stop> build_stops(const std::vector<HeldInstant> &instants,
                              const std::vector<double> &pulse_stops, double t_start,
                              bool strict_ascending) {
    std::vector<Stop> out;
    out.reserve(instants.size() + pulse_stops.size());
    double last = t_start;
    for (const HeldInstant &in : instants) {
        if (!(in.t > last)) {
            if (strict_ascending) {
                throw std::invalid_argument(
                    "run_held: the plan's instants must be after the start and ascending, got " +
                    std::to_string(in.t) + " after " + std::to_string(last));
            }
            continue;
        }
        out.push_back({in.t, &in, false});
        last = in.t;
    }
    std::vector<double> pulses(pulse_stops);
    std::sort(pulses.begin(), pulses.end());
    for (double t : pulses) {
        if (!(t > t_start))
            continue;
        out.push_back({t, nullptr, true});
    }
    // An instant and a pulse stop on one double are one stop: the instant,
    // restarted as a pulse stop is.
    std::stable_sort(out.begin(), out.end(), [](const Stop &a, const Stop &b) {
        return a.t < b.t || (a.t == b.t && a.instant != nullptr && b.instant == nullptr);
    });
    std::vector<Stop> merged;
    merged.reserve(out.size());
    for (const Stop &s : out) {
        if (!merged.empty() && merged.back().t == s.t) {
            merged.back().pulse = merged.back().pulse || s.pulse;
            continue;
        }
        merged.push_back(s);
    }
    return merged;
}

// Whether `flips` set the slot `slot`.
bool sets(const std::vector<HeldFlip> &flips, int slot) {
    return std::any_of(flips.begin(), flips.end(),
                       [&](const HeldFlip &fl) { return fl.slot == slot; });
}

// A switch that turns at one instant, which can be several times a rounding error apart.
struct Turn {
    int slot;
    double before; // what it holds before the instant
    double after;  // and past all of it
    int rounding;  // HeldFlip::rounding
};

// The switches that turn at one instant.
class Turns {
  public:
    // Adds those of `in`, which the run has not set yet.
    void add(const HeldInstant &in, const Host &host) {
        if (in.flips.empty())
            return;
        if (!reach(in.t, host))
            *this = Turns{};
        apart_ = apart_ || (!turns_.empty() && in.t != last_);
        last_ = in.t;
        for (const HeldFlip &fl : in.flips) {
            const auto it = std::find_if(turns_.begin(), turns_.end(),
                                         [&](const Turn &turn) { return turn.slot == fl.slot; });
            if (it == turns_.end())
                turns_.push_back({fl.slot, host.branch(fl.slot), fl.value, fl.rounding});
            else
                it->after = fl.value;
        }
    }

    // Leaves out the switches of `moved`, which an event has set.
    void drop(const std::vector<HeldFlip> &moved) {
        turns_.erase(std::remove_if(turns_.begin(), turns_.end(),
                                    [&](const Turn &turn) { return sets(moved, turn.slot); }),
                     turns_.end());
    }

    bool reach(double t, const Host &host) const {
        return !turns_.empty() && host.one_instant(last_, t);
    }

    // Where the last of them turns.
    double last() const { return last_; }

    // Those the instant leaves changed: not a switch that holds at one time alone (`time == 2`).
    // None where the order they turn in is exact.
    std::vector<Turn> in_rounding() const {
        std::vector<Turn> out;
        std::copy_if(turns_.begin(), turns_.end(), std::back_inserter(out),
                     [](const Turn &turn) { return turn.before != turn.after; });
        if (out.size() < 2 ||
            std::none_of(out.begin(), out.end(), [&](const Turn &turn) { return rounded(turn); }))
            out.clear();
        return out;
    }

    // Whether the time of `turn` can be told from the others' no better than its rounding.
    bool rounded(const Turn &turn) const { return turn.rounding >= (apart_ ? 1 : 2); }

  private:
    std::vector<Turn> turns_;
    double last_ = 0.0;
    bool apart_ = false; // whether they turn at more than one time
};

// Dynamic schedule of stops (G2, #2056): starts as a zero-copy view over
// plan.instants / plan.stops, and replaces all future stops after `t_now` when
// an event moves a scheduled clock, switch, or smooth pulse.
struct StopSchedule {
    std::vector<HeldInstant> dyn_instants;
    std::vector<Stop> stops;
    std::size_t idx = 0;

    StopSchedule(const HeldPlan &plan, double t_start)
        : stops(build_stops(plan.instants, plan.stops, t_start, /*strict_ascending=*/true)),
          start_over_(plan.start_over) {}

    bool has_next() const { return idx < stops.size(); }
    const Stop *peek() const { return idx < stops.size() ? &stops[idx] : nullptr; }
    double next_time() const {
        return idx < stops.size() ? stops[idx].t : std::numeric_limits<double>::infinity();
    }
    void advance() {
        if (idx < stops.size())
            ++idx;
    }
    // The plan `rr` the events `fired` at `t_now` gave the rest of the run. It starts from the
    // clocks as the run integrated them, which can stand a rounding error to either side of a
    // crossing that is here. What those events do not move keeps to this plan there: the new one
    // neither leaves out a crossing still due nor has one the run has taken again.
    void replace_after(double t_now, HeldRescheduleResult &&rr, const std::vector<int> &fired,
                       const HeldPlan &plan, const Host &host) {
        std::set<int> slots;
        std::set<int> triggers;
        for (const int ei : fired) {
            const HeldEventMeta &meta = plan.event_meta.at(static_cast<std::size_t>(ei));
            slots.insert(meta.moved_slots.begin(), meta.moved_slots.end());
            triggers.insert(meta.moved_triggers.begin(), meta.moved_triggers.end());
        }
        for (const int k : slots)
            taken_.erase(k);
        for (const int ei : triggers)
            taken_.erase(trigger_key(ei));
        drop_taken(rr.instants);
        for (const HeldInstant &due : still_due(t_now, rr.instants, slots, triggers, host))
            merge(due, rr.instants);
        dyn_instants = std::move(rr.instants);
        stops = build_stops(dyn_instants, rr.stops, t_now, /*strict_ascending=*/false);
        idx = 0;
    }

    // The event crossings to read at `t`: those the plan has there, `at_t`, and those it has a
    // rounding error later, at the next stop. An event whose trigger holds already fires with the
    // others, as one tied with them. A strict trigger does not hold yet at its crossing (contract
    // D17), so it waits for its own stop unless another such trigger is read at `t`. So does one
    // that the last run ended on: its clock may read either side here.
    const std::vector<HeldEventStop> &event_stops(const std::vector<HeldEventStop> &at_t, double t,
                                                  const Host &host) {
        const Stop *next = peek();
        if (next == nullptr || next->instant == nullptr || next->instant->event_stops.empty() ||
            next->t <= start_over_ || !host.one_instant(t, next->t))
            return at_t;
        const bool past_a_crossing =
            std::any_of(at_t.begin(), at_t.end(),
                        [](const HeldEventStop &st) { return st.moved_from_crossing; });
        read_ = at_t;
        for (const HeldEventStop &st : next->instant->event_stops) {
            if (st.moved_from_crossing && !past_a_crossing)
                continue;
            read_.push_back(st);
            read_.back().to_come = true;
        }
        return read_;
    }

    // The run is at `in`, whose switches it has not set yet.
    void took(const HeldInstant &in, const Host &host) {
        turned_.add(in, host);
        for (const HeldFlip &fl : in.flips)
            taken_[fl.slot] = in.t;
        for (const HeldEventStop &st : in.event_stops)
            taken_[trigger_key(st.event_idx)] = in.t;
    }

    // An event has set the switches of `moved`, whatever the plan had them do.
    void moved(const std::vector<HeldFlip> &moved) { turned_.drop(moved); }

    // The switches that turn at the instant `t` is in, those still to come with those it has set.
    Turns turns(double t, const Host &host) const {
        Turns all = turned_.reach(t, host) ? turned_ : Turns{};
        for (std::size_t i = idx; i < stops.size() && host.one_instant(t, stops[i].t); ++i)
            if (stops[i].instant != nullptr)
                all.add(*stops[i].instant, host);
        return all;
    }

  private:
    template <class List, class LeftOut> static void drop(List &list, const LeftOut &left_out) {
        list.erase(std::remove_if(list.begin(), list.end(), left_out), list.end());
    }

    // A switch's key in `taken_` is its slot, and a trigger's -1 less its event's index.
    static int trigger_key(int event_idx) { return -1 - event_idx; }

    static bool crosses(const HeldInstant &in, int key) {
        return key >= 0 ? sets(in.flips, key)
                        : std::any_of(in.event_stops.begin(), in.event_stops.end(),
                                      [&](const HeldEventStop &st) {
                                          return trigger_key(st.event_idx) == key;
                                      });
    }

    // Drops from `next` each crossing the run has taken. A plan that starts from a clock as the run
    // integrated it has the crossing again where the clock stands short of it, by the rounding of
    // every step: beside a fast species that is thousands of doubles, not one instant's. It is
    // the one nearer to when the run took it than to the next one this plan has.
    void drop_taken(std::vector<HeldInstant> &next) {
        for (auto it = taken_.begin(); it != taken_.end();) {
            const auto [key, t_taken] = *it;
            const auto has = [key = key](const HeldInstant &in) { return crosses(in, key); };
            const auto again = std::find_if(next.begin(), next.end(), has);
            const auto due = std::find_if(
                stops.begin() + static_cast<std::ptrdiff_t>(idx), stops.end(),
                [&](const Stop &s) { return s.instant != nullptr && has(*s.instant); });
            if (again == next.end() ||
                (due != stops.end() && again->t - t_taken >= std::fabs(due->t - again->t))) {
                it = taken_.erase(it); // its clocks are past it, and stay so
                continue;
            }
            const auto of_slot = [key = key](const HeldFlip &fl) { return fl.slot == key; };
            drop(again->flips, of_slot);
            drop(again->row_flips, of_slot);
            drop(again->event_stops,
                 [key = key](const HeldEventStop &st) { return trigger_key(st.event_idx) == key; });
            if (again->flips.empty() && again->event_stops.empty())
                next.erase(again);
            ++it;
        }
    }

    // What this plan has due a rounding error after `t_now` and `next` leaves out: its switches and
    // its triggers' crossings, less those of `slots` and `triggers`, which the events moved.
    std::vector<HeldInstant> still_due(double t_now, const std::vector<HeldInstant> &next,
                                       std::set<int> slots, std::set<int> triggers,
                                       const Host &host) const {
        std::vector<HeldInstant> due;
        for (std::size_t i = idx; i < stops.size() && host.one_instant(t_now, stops[i].t); ++i)
            if (stops[i].instant != nullptr)
                due.push_back(*stops[i].instant);
        if (due.empty())
            return due;
        for (const HeldInstant &in : next) {
            if (!host.one_instant(t_now, in.t))
                break;
            for (const HeldFlip &fl : in.flips)
                slots.insert(fl.slot);
            for (const HeldEventStop &st : in.event_stops)
                triggers.insert(st.event_idx);
        }
        const auto of_a_slot = [&](const HeldFlip &fl) { return slots.count(fl.slot) != 0; };
        for (HeldInstant &in : due) {
            drop(in.flips, of_a_slot);
            drop(in.row_flips, of_a_slot);
            drop(in.event_stops,
                 [&](const HeldEventStop &st) { return triggers.count(st.event_idx) != 0; });
        }
        drop(due, [](const HeldInstant &in) { return in.flips.empty() && in.event_stops.empty(); });
        return due;
    }

    // Adds `in` to `plan`, in the order of a plan: its instants by time, and each one's switches
    // and events by index.
    static void merge(const HeldInstant &in, std::vector<HeldInstant> &plan) {
        const auto at =
            std::lower_bound(plan.begin(), plan.end(), in.t,
                             [](const HeldInstant &other, double t) { return other.t < t; });
        if (at == plan.end() || at->t != in.t) {
            plan.insert(at, in);
            return;
        }
        const auto add = [](auto &to, const auto &from, const auto &before) {
            to.insert(to.end(), from.begin(), from.end());
            std::stable_sort(to.begin(), to.end(), before);
        };
        const auto by_slot = [](const HeldFlip &a, const HeldFlip &b) { return a.slot < b.slot; };
        add(at->flips, in.flips, by_slot);
        add(at->row_flips, in.row_flips, by_slot);
        add(at->event_stops, in.event_stops, [](const HeldEventStop &a, const HeldEventStop &b) {
            return a.event_idx < b.event_idx;
        });
        if (at->clocks.empty()) {
            at->clocks = in.clocks;
            at->clock_values = in.clock_values;
        }
    }

    double start_over_; // HeldPlan::start_over
    std::vector<HeldEventStop> read_;
    Turns turned_; // the switches the run has set at its last instant
    // When the run took the last crossing of each switch and trigger, until a plan has it past.
    std::map<int, double> taken_;
};

// Whether every value of `v` is finite.
bool all_finite(const std::vector<double> &v) {
    return std::all_of(v.begin(), v.end(), [](double z) { return std::isfinite(z); });
}

// Checks the clocks an instant lists against the model's `n` species.
void check_clocks(const HeldInstant &in, int n) {
    if (in.clocks.size() != in.clock_values.size())
        throw std::invalid_argument("run_held: an instant at t = " + std::to_string(in.t) +
                                    " has " + std::to_string(in.clock_values.size()) +
                                    " clock values for " + std::to_string(in.clocks.size()) +
                                    " clocks");
    for (int i : in.clocks)
        if (i < 0 || i >= n)
            throw std::invalid_argument("run_held: an instant at t = " + std::to_string(in.t) +
                                        " names clock species " + std::to_string(i) +
                                        ", which the model does not have");
}

// Where the flows `f` at instant `in` are not finite on the branches just set:
// moves each clock the instant lists to where the plan has it (contract D7),
// where the run integrated it within one instant of there and not on it, and
// reads the flows again.
void land_clocks(Integrator &integ, const Host &host, const HeldInstant &in, double t,
                 std::vector<double> &f) {
    double *x = integ.state();
    bool moved = false;
    for (std::size_t k = 0; k < in.clocks.size(); ++k) {
        const auto i = static_cast<std::size_t>(in.clocks[k]);
        const double v = in.clock_values[k];
        if (x[i] == v || !std::isfinite(v) || !host.one_instant(x[i], v))
            continue;
        x[i] = v;
        moved = true;
    }
    if (moved)
        integ.flows(t, x, f.data());
}

// The τ of flip `fl` in column `j`: 0 where the plan gives none.
double tau_of(const HeldFlip &fl, int j) {
    return fl.tau.empty() ? 0.0 : fl.tau[static_cast<std::size_t>(j)];
}

// How fast flip `fl`'s crossing moves in column `j`, bends too: 0 where the
// plan gives none.
double moves_of(const HeldFlip &fl, int j) {
    return fl.moves.empty() ? 0.0 : fl.moves[static_cast<std::size_t>(j)];
}

// How fast its crossing moves, a jump's or a bend's.
double flip_rate_for_col(const HeldFlip &fl, int j) {
    const double tf = tau_of(fl, j);
    const double mf = moves_of(fl, j);
    return (tf != 0.0 || !std::isfinite(tf)) ? tf : mf;
}

std::vector<double> speeds_of(const HeldFlip &fl, int nc) {
    std::vector<double> speeds(static_cast<std::size_t>(nc), 0.0);
    for (int j = 0; j < nc; ++j)
        speeds[static_cast<std::size_t>(j)] = flip_rate_for_col(fl, j);
    return speeds;
}

// The columns' jump at one instant (G5, G7 step 6, D12).
class Jump {
  public:
    Jump(Integrator &integ, Host &host, const HeldInstant &in)
        : integ_(integ), host_(host), in_(in), n_(static_cast<std::size_t>(integ.size())),
          nc_(integ.columns()) {}

    bool any() const {
        if (nc_ == 0)
            return false;
        for (const HeldFlip &fl : in_.flips) {
            if (!fl.tau.empty() && fl.tau.size() != static_cast<std::size_t>(nc_))
                throw std::invalid_argument("run_held: a flip at t = " + std::to_string(in_.t) +
                                            " has " + std::to_string(fl.tau.size()) +
                                            " tau entries for " + std::to_string(nc_) + " columns");
            if (!fl.moves.empty() && fl.moves.size() != static_cast<std::size_t>(nc_))
                throw std::invalid_argument("run_held: a flip at t = " + std::to_string(in_.t) +
                                            " has " + std::to_string(fl.moves.size()) +
                                            " moves entries for " + std::to_string(nc_) +
                                            " columns");
            if (!fl.in_rhs)
                continue;
            for (int j = 0; j < nc_; ++j)
                if (jump_tau(fl, j) != 0.0) // NaN too: refused below
                    return true;
        }
        return false;
    }

    void before(double t, const double *x) {
        s_before_.assign(integ_.sensitivities(), integ_.sensitivities() + n_ * nc_);
        f_before_.assign(n_, 0.0);
        integ_.flows(t, x, f_before_.data());
        old_.clear();
        std::vector<HeldFlip> leaves(in_.flips.begin(), in_.flips.end());
        for (std::size_t k = 0; k < leaves.size(); ++k) {
            old_.push_back(host_.branch(leaves[k].slot));
            leaves[k].value = old_.back();
        }
        host_.require_finite_before(t, x, f_before_.data(), leaves);
    }

    void seed(const std::vector<double> &s_before, const std::vector<double> &f_before,
              const std::vector<double> &old_vals) {
        s_before_ = s_before;
        f_before_ = f_before;
        old_ = old_vals;
    }

    std::vector<double> after(double t, const double *x, const std::vector<double> &f_after,
                              const std::vector<int> &extra_at_a_tie = {},
                              const std::vector<int> &extra_no_tau = {}) {
        std::vector<double> s = s_before_;
        std::vector<int> at_a_tie;
        std::vector<int> no_tau;
        auto in_vec = [](const std::vector<int> &v, int j) {
            return std::find(v.begin(), v.end(), j) != v.end();
        };
        for (int j = 0; j < nc_; ++j) {
            if (in_vec(extra_no_tau, j)) {
                no_tau.push_back(j);
                continue;
            }
            if (in_vec(extra_at_a_tie, j)) {
                at_a_tie.push_back(j);
                continue;
            }
            std::map<double, std::vector<std::size_t>> groups;
            bool finite = true;
            bool moved = false;
            for (std::size_t k = 0; k < in_.flips.size(); ++k) {
                const HeldFlip &fl = in_.flips[k];
                if (!fl.in_rhs)
                    continue;
                const double tau = jump_tau(fl, j);
                finite = finite && std::isfinite(tau);
                moved = moved || tau != 0.0;
                if (std::isfinite(tau))
                    groups[tau].push_back(k);
            }
            if (!finite) {
                no_tau.push_back(j);
                continue;
            }
            if (!moved)
                continue;
            const double *sj = s_before_.data() + static_cast<std::size_t>(j) * n_;
            std::vector<double> got;
            if (groups.size() == 1) {
                got = step(sj, f_before_, f_after, groups.begin()->first);
            } else if (!both_orders(t, x, sj, groups, f_after, got)) {
                at_a_tie.push_back(j);
                continue;
            }
            std::copy(got.begin(), got.end(), s.begin() + static_cast<std::ptrdiff_t>(j * n_));
        }
        if (!at_a_tie.empty() || !no_tau.empty())
            host_.refuse_columns(t, at_a_tie, no_tau);
        return s;
    }

  private:
    double jump_tau(const HeldFlip &fl, int j) const {
        const double tau = tau_of(fl, j);
        if (tau != 0.0)
            return tau;
        const double m = moves_of(fl, j);
        return m != 0.0 && std::isfinite(m) && integ_.frame_owns(j, m) ? m : 0.0;
    }

    std::vector<double> step(const double *s, const std::vector<double> &f_a,
                             const std::vector<double> &f_b, double tau) const {
        crossing::Batch b;
        b.n = n_;
        b.np = 1;
        b.s_before.assign(s, s + n_);
        b.f_before = f_a;
        b.f_after = f_b;
        b.tau = {tau};
        return crossing::batch_jump(b);
    }

    bool flows_on(double t, const double *x, const std::vector<std::size_t> &on,
                  std::vector<double> &f) {
        auto hit = partial_.find(on);
        if (hit == partial_.end()) {
            std::vector<HeldFlip> set(in_.flips.begin(), in_.flips.end());
            for (std::size_t k = 0; k < set.size(); ++k)
                set[k].value = old_[k];
            for (std::size_t k : on)
                set[k].value = in_.flips[k].value;
            host_.flip(set);
            bool dep_rhs = false;
            host_.update_dependents(t, x, dep_rhs);
            integ_.parameters_changed();
            std::vector<double> got(n_, 0.0);
            integ_.flows(t, x, got.data());
            host_.flip(in_.flips);
            host_.update_dependents(t, x, dep_rhs);
            integ_.parameters_changed();
            hit = partial_.emplace(on, std::move(got)).first;
        }
        f = hit->second;
        return std::all_of(f.begin(), f.end(), [](double v) { return std::isfinite(v); });
    }

    bool both_orders(double t, const double *x, const double *s,
                     const std::map<double, std::vector<std::size_t>> &groups,
                     const std::vector<double> &f_after, std::vector<double> &got) {
        std::vector<std::pair<double, const std::vector<std::size_t> *>> order;
        for (const auto &[tau, members] : groups)
            order.emplace_back(tau, &members);
        std::vector<double> scale(n_, 0.0);
        std::vector<std::size_t> terms(n_, 0);
        auto count = [&](const std::vector<double> &f, double tau) {
            for (std::size_t i = 0; i < n_; ++i) {
                const double term = std::fabs(f[i] * tau);
                if (term != 0.0) {
                    scale[i] += term;
                    ++terms[i];
                }
            }
        };
        auto compose = [&](bool ascending, std::vector<double> &out) {
            out.assign(s, s + n_);
            std::vector<double> f_prev = f_before_;
            std::vector<std::size_t> on;
            const std::size_t m = order.size();
            for (std::size_t g = 0; g < m; ++g) {
                const auto &[tau, members] = order[ascending ? g : m - 1 - g];
                on.insert(on.end(), members->begin(), members->end());
                std::sort(on.begin(), on.end());
                std::vector<double> f_next;
                if (g + 1 == m) {
                    f_next = f_after;
                } else if (!flows_on(t, x, on, f_next)) {
                    return false;
                }
                count(f_prev, tau);
                count(f_next, tau);
                out = step(out.data(), f_prev, f_next, tau);
                f_prev = std::move(f_next);
            }
            return true;
        };
        std::vector<double> up;
        std::vector<double> down;
        if (!compose(true, up) || !compose(false, down))
            return false;
        for (std::size_t i = 0; i < n_; ++i) {
            crossing::Sum diff;
            diff.value = up[i] - down[i];
            diff.scale = scale[i] + 2.0 * std::fabs(s[i]);
            diff.terms = terms[i] + (s[i] != 0.0 ? 2 : 0);
            if (!crossing::zero_to_within_rounding(diff))
                return false;
        }
        got = std::move(up);
        return true;
    }

    Integrator &integ_;
    Host &host_;
    const HeldInstant &in_;
    std::size_t n_;
    int nc_;
    std::vector<double> s_before_;
    std::vector<double> f_before_;
    std::vector<double> old_;
    std::map<std::vector<std::size_t>, std::vector<double>> partial_;
};

// ── Rooted surfaces and G9 classification (issue #2055) ──────────────────────

// Value a rooted slot holds at an off-surface residual value `u`.
double slot_value_at(const HeldRootSlot &sl, double u, double roundn_scale) {
    if (std::isnan(u)) {
        switch (sl.surface_kind) {
        case HeldSurfaceKind::Zero:
            if (sl.holds == HeldHolds::Gt || sl.holds == HeldHolds::Ge || sl.holds == HeldHolds::Eq)
                return 0.0;
            if (sl.holds == HeldHolds::Ne)
                return 1.0;
            return u;
        default:
            return u;
        }
    }
    switch (sl.surface_kind) {
    case HeldSurfaceKind::Zero: {
        const double us = static_cast<double>(sl.sign) * u;
        switch (sl.holds) {
        case HeldHolds::Gt:
            return us > 0.0 ? 1.0 : 0.0;
        case HeldHolds::Ge:
            return us >= 0.0 ? 1.0 : 0.0;
        case HeldHolds::Eq:
            return us == 0.0 ? 1.0 : 0.0;
        case HeldHolds::Ne:
            return us != 0.0 ? 1.0 : 0.0;
        case HeldHolds::Sgn:
            return us > 0.0 ? 1.0 : (us < 0.0 ? -1.0 : 0.0);
        }
        return 0.0;
    }
    case HeldSurfaceKind::Floor:
        return std::floor(u);
    case HeldSurfaceKind::Ceil:
        return std::ceil(u);
    case HeldSurfaceKind::Trunc:
        return std::trunc(u);
    case HeldSurfaceKind::HalfIntegers: {
        const double k = sl.is_rint ? std::nearbyint(u) : std::round(u);
        return roundn_scale != 1.0 ? k / roundn_scale : k;
    }
    case HeldSurfaceKind::Knots: {
        if (sl.knots.empty())
            return 0.0;
        int count = u > sl.knots[0] ? 1 : 0;
        for (std::size_t j = 1; j < sl.knots.size(); ++j)
            if (u >= sl.knots[j])
                ++count;
        return static_cast<double>(count);
    }
    }
    return 0.0;
}

// Whether residual `u` sits exactly on a surface of `root`, and if so which
// boundary value `boundary_val` it sits on.
bool on_exact_surface(const HeldRoot &root, double u, double &boundary_val) {
    if (!std::isfinite(u))
        return false;
    switch (root.surface_kind) {
    case HeldSurfaceKind::Zero:
        if (u == 0.0) {
            boundary_val = 0.0;
            return true;
        }
        return false;
    case HeldSurfaceKind::Floor:
    case HeldSurfaceKind::Ceil:
        if (u == std::floor(u)) {
            boundary_val = u;
            return true;
        }
        return false;
    case HeldSurfaceKind::Trunc:
        if (u != 0.0 && u == std::trunc(u)) {
            boundary_val = u;
            return true;
        }
        return false;
    case HeldSurfaceKind::HalfIntegers: {
        const double f = std::floor(u);
        if (u - f == 0.5) {
            boundary_val = u;
            return true;
        }
        return false;
    }
    case HeldSurfaceKind::Knots:
        for (double kv : root.knots) {
            if (u == kv) {
                boundary_val = kv;
                return true;
            }
        }
        return false;
    }
    return false;
}

// The surface of `root` nearest the residual `u`: false where it has none.
bool nearest_surface(const HeldRoot &root, double u, double &boundary_val) {
    if (!std::isfinite(u))
        return false;
    switch (root.surface_kind) {
    case HeldSurfaceKind::Zero:
        boundary_val = 0.0;
        return true;
    case HeldSurfaceKind::Floor:
    case HeldSurfaceKind::Ceil:
        boundary_val = std::round(u);
        return true;
    case HeldSurfaceKind::Trunc:
        boundary_val = std::round(u);
        return boundary_val != 0.0;
    case HeldSurfaceKind::HalfIntegers:
        boundary_val = std::floor(u) + 0.5;
        return true;
    case HeldSurfaceKind::Knots: {
        double best = std::numeric_limits<double>::infinity();
        for (const double kv : root.knots) {
            if (std::fabs(u - kv) < best) {
                best = std::fabs(u - kv);
                boundary_val = kv;
            }
        }
        return std::isfinite(best);
    }
    }
    return false;
}

// Active cell bounds [lo, hi] for a cell-bounded root given its current slot value.
void cell_bounds_of(const HeldRoot &root, double slot_val, double roundn_scale, double &lo,
                    double &hi) {
    lo = -std::numeric_limits<double>::infinity();
    hi = std::numeric_limits<double>::infinity();
    if (!std::isfinite(slot_val))
        return;
    switch (root.surface_kind) {
    case HeldSurfaceKind::Zero:
        return;
    case HeldSurfaceKind::Floor:
        lo = slot_val;
        hi = slot_val + 1.0;
        return;
    case HeldSurfaceKind::Ceil:
        lo = slot_val - 1.0;
        hi = slot_val;
        return;
    case HeldSurfaceKind::Trunc:
        if (slot_val == 0.0) {
            lo = -1.0;
            hi = 1.0;
        } else if (slot_val > 0.0) {
            lo = slot_val;
            hi = slot_val + 1.0;
        } else {
            lo = slot_val - 1.0;
            hi = slot_val;
        }
        return;
    case HeldSurfaceKind::HalfIntegers: {
        const double k = std::round(slot_val * roundn_scale);
        lo = k - 0.5;
        hi = k + 0.5;
        return;
    }
    case HeldSurfaceKind::Knots: {
        const int idx = static_cast<int>(std::llround(slot_val));
        const int m = static_cast<int>(root.knots.size());
        if (idx > 0 && idx <= m)
            lo = root.knots[static_cast<std::size_t>(idx - 1)];
        if (idx >= 0 && idx < m)
            hi = root.knots[static_cast<std::size_t>(idx)];
        return;
    }
    }
}

// Slot values on the negative side (`u < c`), on the surface (`u == c`), and
// on the positive side (`u > c`) of boundary `c`.
void slot_values_at_boundary(const HeldRootSlot &sl, double c, double roundn_scale, double &v_neg,
                             double &v_zero, double &v_pos) {
    switch (sl.surface_kind) {
    case HeldSurfaceKind::Zero:
        v_neg = slot_value_at(sl, -1.0, 1.0);
        v_zero = slot_value_at(sl, 0.0, 1.0);
        v_pos = slot_value_at(sl, 1.0, 1.0);
        return;
    case HeldSurfaceKind::Floor: {
        const double k = std::round(c);
        v_neg = k - 1.0;
        v_zero = k;
        v_pos = k;
        return;
    }
    case HeldSurfaceKind::Ceil: {
        const double k = std::round(c);
        v_neg = k;
        v_zero = k;
        v_pos = k + 1.0;
        return;
    }
    case HeldSurfaceKind::Trunc: {
        const double k = std::round(c);
        if (k > 0.0) {
            v_neg = k - 1.0;
            v_zero = k;
            v_pos = k;
        } else {
            v_neg = k;
            v_zero = k;
            v_pos = k + 1.0;
        }
        return;
    }
    case HeldSurfaceKind::HalfIntegers: {
        const double k = std::floor(c);
        v_neg = roundn_scale != 1.0 ? k / roundn_scale : k;
        v_pos = roundn_scale != 1.0 ? (k + 1.0) / roundn_scale : (k + 1.0);
        v_zero = slot_value_at(sl, c, roundn_scale);
        return;
    }
    case HeldSurfaceKind::Knots: {
        std::size_t first = sl.knots.size();
        std::size_t last = 0;
        for (std::size_t j = 0; j < sl.knots.size(); ++j) {
            if (sl.knots[j] == c) {
                if (first == sl.knots.size())
                    first = j;
                last = j;
            }
        }
        if (first == sl.knots.size()) {
            v_neg = v_zero = v_pos = slot_value_at(sl, c, 1.0);
            return;
        }
        v_neg = static_cast<double>(first);
        v_pos = static_cast<double>(last + 1);
        v_zero = slot_value_at(sl, c, 1.0);
        return;
    }
    }
}

// Computes sparse g_x · f + g_t using crossing::dot_plus_scaled.
crossing::Sum sparse_gdot(const std::vector<int> &sp, const std::vector<double> &gx, double gt,
                          const std::vector<double> &f, const std::vector<double> &f_scale,
                          const std::vector<std::size_t> &f_terms) {
    const std::size_t m = sp.size();
    std::vector<double> fv(m), fs(m);
    std::vector<std::size_t> ft(m);
    for (std::size_t i = 0; i < m; ++i) {
        const auto s = static_cast<std::size_t>(sp[i]);
        fv[i] = f[s];
        fs[i] = f_scale[s];
        ft[i] = f_terms[s];
    }
    return crossing::dot_plus_scaled(gx.data(), fv.data(), fs.data(), ft.data(), m, gt);
}

// Evaluates flows (with scale) on the current branches at (t, x). When the
// state sits exactly on surface `g == 0` with nonzero gradient `sp/gx`, checks
// for a removable/one-sided jump on side `side` (+1 or -1) such as
// `atan(1/X)` at `X = 0` on `X < 0` (PR #2302 review, #2055): if f at `x`
// disagrees with the converging limit along `side * gx / |gx|^2` (or is
// non-finite while the limit converges cleanly), replaces those entries with
// the one-sided limit and sets `used_limit = true`.
void flows_on_side(Integrator &integ, double t, const double *x, int n, const std::vector<int> &sp,
                   const std::vector<double> &gx, int side, bool exact_on_surface,
                   std::vector<double> &f, std::vector<double> &f_scale,
                   std::vector<std::size_t> &f_terms, bool &used_limit) {
    used_limit = false;
    integ.flows_with_scale(t, x, f.data(), f_scale.data(), f_terms.data());
    if (!exact_on_surface || side == 0 || sp.empty())
        return;
    double norm2 = 0.0;
    double x_scale = 1.0;
    for (std::size_t i = 0; i < sp.size(); ++i) {
        norm2 += gx[i] * gx[i];
        x_scale = std::max(x_scale, std::fabs(x[sp[i]]));
    }
    if (!(norm2 > 0.0) || !std::isfinite(norm2))
        return;
    const double norm = std::sqrt(norm2);
    const double delta = std::ldexp(1.0, -40) * x_scale;
    const auto eval_at = [&](double mult, std::vector<double> &out) {
        std::vector<double> xp(x, x + n);
        const double step = static_cast<double>(side) * mult * delta / norm;
        for (std::size_t i = 0; i < sp.size(); ++i)
            xp[static_cast<std::size_t>(sp[i])] += step * gx[i];
        out.assign(static_cast<std::size_t>(n), 0.0);
        integ.flows(t, xp.data(), out.data());
    };
    std::vector<double> fh, f1, f2;
    eval_at(0.5, fh);
    eval_at(1.0, f1);
    eval_at(2.0, f2);
    const double eps = std::numeric_limits<double>::epsilon();
    for (int i = 0; i < n; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        if (!std::isfinite(fh[ui]) || !std::isfinite(f1[ui]) || !std::isfinite(f2[ui]))
            continue;
        const double mag = std::max(std::fabs(f1[ui]), 1.0);
        const double d_lo = std::fabs(f1[ui] - fh[ui]);
        const double d_hi = std::fabs(f2[ui] - f1[ui]);
        // Must be converging to a finite limit as step halves (rules out log(x), 1/x).
        // When f[ui] is non-finite on the surface, require tight rounding-level
        // convergence (64*eps*mag) so scaled logarithmic poles like 1e5 + 1e-7*log(x)
        // never bypass D8's solver.branch_not_finite refusal.
        const double conv_floor = (!std::isfinite(f[ui]) ? 64.0 * eps : 1e-12) * mag;
        if (!(d_lo <= 1e-4 * mag && d_lo <= 0.75 * d_hi + conv_floor))
            continue;
        const double limit = 2.0 * fh[ui] - f1[ui];
        const double tol = 100.0 * std::max(d_hi, 1e-12 * mag);
        if (!std::isfinite(f[ui]) || std::fabs(f[ui] - limit) > tol) {
            f[ui] = limit;
            f_scale[ui] = std::max(f_scale[ui], std::fabs(limit));
            if (f_terms[ui] == 0 && limit != 0.0)
                f_terms[ui] = 1;
            used_limit = true;
        }
    }
}

// Issue #2377 (D8's owed case): at a restart (t, x) whose flows `f` are
// finite, a column whose right-hand side is not finite there while the column
// itself is, as d/dXth of (X - Xth)^0.9 on X = Xth, starts from its right-hand
// side read a small step along `f`, inside the branches just set. Writes those
// columns of `fs` and hands `fs` to the integrator for the restart, with the
// refusal D8 makes here, which the integrator raises where it cannot resolve
// the columns from that start. Leaves `fs` as it was where that read is not
// finite either, or the integrator cannot take it, and D8 refuses it as before.
void columns_inside(Integrator &integ, Host &host, double t, const double *x,
                    const std::vector<double> &f, const double *s, std::vector<double> &fs) {
    const int n = integ.size();
    const auto un = static_cast<std::size_t>(n);
    const std::size_t m = un * static_cast<std::size_t>(integ.columns());
    if (!all_finite(f) || !std::all_of(s, s + m, [](double v) { return std::isfinite(v); }))
        return;
    double x_scale = 1.0;
    double f_max = 0.0;
    for (int i = 0; i < n; ++i) {
        x_scale = std::max(x_scale, std::fabs(x[i]));
        f_max = std::max(f_max, std::fabs(f[i]));
    }
    if (!(f_max > 0.0))
        return;
    const double h = std::ldexp(1.0, -40) * x_scale / f_max;
    std::vector<double> xp(x, x + n);
    for (std::size_t i = 0; i < un; ++i)
        xp[i] += h * f[i];
    std::vector<double> fp(un);
    std::vector<double> inside(m);
    if (!integ.flows(t, xp.data(), fp.data(), s, inside.data()))
        return;
    std::vector<double> start = fs;
    for (std::size_t off = 0; off < m; off += un) {
        const auto col = start.begin() + static_cast<std::ptrdiff_t>(off);
        if (!std::all_of(col, col + n, [](double v) { return std::isfinite(v); }))
            std::copy(inside.begin() + static_cast<std::ptrdiff_t>(off),
                      inside.begin() + static_cast<std::ptrdiff_t>(off + un), col);
    }
    if (!all_finite(start))
        return;
    std::exception_ptr refusal;
    try {
        host.require_finite(t, x, f.data(), fs.data());
    } catch (...) {
        refusal = std::current_exception();
    }
    if (refusal && integ.set_columns_start(t, x, s, start.data(), refusal))
        fs = std::move(start);
}

struct SurfaceTask {
    int surface = -1;
    double boundary = 0.0;
    bool exact_on = false;
    bool from_hit = false;
    int parked_exit_side = 0; // non-zero if a parked switch strictly left 0 to this side
    std::vector<double> v_neg;
    std::vector<double> v_zero;
    std::vector<double> v_pos;
    bool two_sided = true;
    int written_side = -1; // valid when two_sided == true: +1 or -1
    std::vector<int> sp;
    std::vector<double> gx;
    double gt = 0.0;
};

struct SettledSurface {
    int surface = -1;
    bool exact_on = false;
    bool from_hit = false;
    bool from_parked_cascade = false;
    bool flipped = false;
    bool has_rhs_jump = false;
    bool rhs_jump_flipped = false;
    bool parked = false;
    bool more_than_one_solution = false;
    bool was_coupled = false;
    bool flow_jumps_on_surface = false;
    int chosen_side = 0;
    std::vector<int> sp;
    std::vector<double> gx;
    double gt = 0.0;
    std::vector<int> scc_surfaces; // other surface indices in the same coupled SCC
};

struct RootSettleInfo {
    std::vector<SettledSurface> surfaces;
    std::vector<HeldFlip> changed_flips; // rooted flips that actually changed value
    std::vector<double> changed_old;     // parallel old values before settle_roots
    std::vector<int> changed_surface;    // parallel surface index (-1 if direct/dependent)
    std::vector<int> moved_off;          // surfaces hit, then moved off by another's flip
    std::vector<int> moved_onto;         // surfaces another's flip moved onto a boundary
};

// Issue #2407: a state crossing can restart a few ulps past its surface
// rather than on it (an event earlier in the run moves the steps, and X -
// Xth lands at 2 ulps). Where the columns' right-hand side is not finite on
// the surface, as d/dXth of (X - Xth)^p for p < 1 on X = Xth, it is finite
// there but too large to resolve: CVODES takes steps too small to move the
// state, which pass its error test because the state does not move, and the
// columns drift over them with no warning.
// For each surface crossed at (t, x), on it or left behind by less than
// 2^-20 of its species' scale, reads the columns' right-hand side at the
// point of the surface a step along its gradient reaches (to the bit, or
// none is read), and where it is not finite there while the flows are,
// hands the integrator the refusal D8 makes there, as columns_inside does on
// the surface: the run that cannot leave this start is refused as one whose
// crossing lands on the surface is. Whether the run has left a start, on
// the surface or past it, is read on the species of the surfaces crossed.
void watch_columns_past_surfaces(Integrator &integ, Host &host, const HeldPlan &plan, double t,
                                 const double *x, const double *s,
                                 const std::vector<SettledSurface> &surfaces) {
    const int n = integ.size();
    const int nc = integ.columns();
    if (nc <= 0 || s == nullptr)
        return;
    const auto un = static_cast<std::size_t>(n);
    for (const SettledSurface &ss : surfaces) {
        if (!ss.from_hit || !ss.flipped || ss.surface < 0 ||
            ss.surface >= static_cast<int>(plan.roots.size()) ||
            plan.roots[static_cast<std::size_t>(ss.surface)].surface_kind != HeldSurfaceKind::Zero)
            continue;
        std::vector<int> sp;
        std::vector<double> gx;
        double gt = 0.0;
        host.eval_root_grad(ss.surface, t, x, sp, gx, gt);
        double norm2 = 0.0;
        for (const double v : gx)
            norm2 += v * v;
        if (sp.empty() || !(norm2 > 0.0) || !std::isfinite(norm2))
            continue;
        std::vector<double> xs(x, x + n);
        double g = host.eval_root(ss.surface, t, x);
        for (int step = 0; step < 2 && g != 0.0 && std::isfinite(g); ++step) {
            for (std::size_t k = 0; k < sp.size(); ++k)
                xs[static_cast<std::size_t>(sp[k])] -= g * gx[k] / norm2;
            g = host.eval_root(ss.surface, t, xs.data());
        }
        if (g != 0.0)
            continue;
        double scale = 1.0;
        double moved = 0.0;
        for (const int i : sp) {
            const auto u = static_cast<std::size_t>(i);
            scale = std::max(scale, std::fabs(x[i]));
            moved = std::max(moved, std::fabs(xs[u] - x[i]));
        }
        if (!(moved < std::ldexp(scale, -20)))
            continue;
        std::vector<double> f_on(un);
        std::vector<double> fs_on(un * static_cast<std::size_t>(nc));
        if (!integ.flows(t, xs.data(), f_on.data(), s, fs_on.data()) || !all_finite(f_on) ||
            all_finite(fs_on))
            continue;
        std::exception_ptr refusal;
        try {
            host.require_finite(t, xs.data(), f_on.data(), fs_on.data());
        } catch (...) {
            refusal = std::current_exception();
        }
        if (refusal)
            integ.watch_columns_start(t, x, sp, refusal);
    }
}

// Runs G9 classification (contract G9, D13, D16) for the surfaces in `tasks`
// at `(t, x)`. Flips the slots on `host` and notifies `integ`. If a one-sided
// surface limit differed from f(t, x), writes it to `limit_f` and sets
// `has_limit = true`. Returns whether any slot changed, and sets `rhs_changed`
// if any in-RHS slot changed.
bool classify_surfaces(Integrator &integ, Host &host, const HeldPlan &plan, double t,
                       const double *x, std::vector<SurfaceTask> &tasks, bool &rhs_changed,
                       std::vector<double> &limit_f, bool &has_limit,
                       bool allow_second_order_cascade, std::vector<SettledSurface> *settled_out) {
    rhs_changed = false;
    has_limit = false;
    if (tasks.empty())
        return false;
    const int n = integ.size();
    const std::size_t m = tasks.size();

    // Fill boundary values, two-sidedness, and gradients for each surface.
    for (SurfaceTask &tk : tasks) {
        const HeldRoot &root = plan.roots[static_cast<std::size_t>(tk.surface)];
        const std::size_t ns_slots = root.slots.size();
        tk.v_neg.resize(ns_slots);
        tk.v_zero.resize(ns_slots);
        tk.v_pos.resize(ns_slots);
        bool all_neg = true;
        bool all_pos = true;
        for (std::size_t j = 0; j < ns_slots; ++j) {
            const double scale = host.eval_roundn_scale(tk.surface, static_cast<int>(j), t, x);
            slot_values_at_boundary(root.slots[j], tk.boundary, scale, tk.v_neg[j], tk.v_zero[j],
                                    tk.v_pos[j]);
            all_neg = all_neg && (tk.v_zero[j] == tk.v_neg[j]);
            all_pos = all_pos && (tk.v_zero[j] == tk.v_pos[j]);
        }
        if (all_pos && !all_neg) {
            tk.two_sided = true;
            tk.written_side = +1;
        } else if (all_neg && !all_pos) {
            tk.two_sided = true;
            tk.written_side = -1;
        } else if (all_neg && all_pos) {
            tk.two_sided = true;
            tk.written_side = +1;
        } else {
            tk.two_sided = false;
            tk.written_side = 0;
        }
        host.eval_root_grad(tk.surface, t, x, tk.sp, tk.gx, tk.gt);
    }

    // Directed dependency graph: edge a -> b when surface `a` reads a species
    // whose RHS is affected by surface `b` (`b` must be classified before `a`).
    // Tarjan's SCC decomposes into strongly connected components in topological
    // order (dependencies first), so one-way cascades (like `parked_zero_window`
    // where `q - A` feeds `B`'s rate law while `B = 0` feeds only `Y`) classify
    // sequentially without false ambiguity, while mutually coupled surfaces
    // (`joint_pair`, `joint_corner`) classify jointly (D16).
    std::vector<std::vector<std::size_t>> dep_on(m);
    if (m > 1) {
        std::vector<std::unordered_set<int>> reads_sp(m);
        std::vector<std::unordered_set<int>> affects_sp(m);
        for (std::size_t a = 0; a < m; ++a) {
            for (int s : tasks[a].sp)
                reads_sp[a].insert(s);
            const HeldRoot &root = plan.roots[static_cast<std::size_t>(tasks[a].surface)];
            for (const HeldRootSlot &sl : root.slots)
                for (int s : sl.affects)
                    affects_sp[a].insert(s);
        }
        auto intersects = [](const std::unordered_set<int> &u, const std::unordered_set<int> &v) {
            if (u.size() > v.size()) {
                for (int e : v)
                    if (u.count(e))
                        return true;
                return false;
            }
            for (int e : u)
                if (v.count(e))
                    return true;
            return false;
        };
        for (std::size_t a = 0; a < m; ++a) {
            for (std::size_t b = 0; b < m; ++b) {
                if (a != b && intersects(reads_sp[a], affects_sp[b])) {
                    dep_on[a].push_back(b);
                }
            }
        }
    }

    // Tarjan's SCC: emits SCCs with dependencies first.
    std::vector<std::vector<std::size_t>> sccs;
    {
        std::vector<int> disc(m, -1), low(m, 0);
        std::vector<bool> on_stack(m, false);
        std::vector<std::size_t> tarjan_stack;
        int timer = 0;
        std::function<void(std::size_t)> dfs = [&](std::size_t u) {
            disc[u] = low[u] = timer++;
            tarjan_stack.push_back(u);
            on_stack[u] = true;
            for (std::size_t v : dep_on[u]) {
                if (disc[v] < 0) {
                    dfs(v);
                    low[u] = std::min(low[u], low[v]);
                } else if (on_stack[v]) {
                    low[u] = std::min(low[u], disc[v]);
                }
            }
            if (low[u] == disc[u]) {
                std::vector<std::size_t> comp;
                while (true) {
                    const std::size_t w = tarjan_stack.back();
                    tarjan_stack.pop_back();
                    on_stack[w] = false;
                    comp.push_back(w);
                    if (w == u)
                        break;
                }
                std::sort(comp.begin(), comp.end());
                sccs.push_back(std::move(comp));
            }
        };
        for (std::size_t i = 0; i < m; ++i) {
            if (disc[i] < 0)
                dfs(i);
        }
    }

    // Helper: set a surface's slots to side (-1, 0, or +1) and update dependents.
    auto set_surface_side = [&](const SurfaceTask &tk, int side, std::vector<HeldFlip> &flips) {
        const HeldRoot &root = plan.roots[static_cast<std::size_t>(tk.surface)];
        for (std::size_t j = 0; j < root.slots.size(); ++j) {
            const double val = side < 0 ? tk.v_neg[j] : (side > 0 ? tk.v_pos[j] : tk.v_zero[j]);
            flips.push_back(HeldFlip{root.slots[j].slot, val, root.slots[j].in_rhs, {}, {}});
        }
    };

    // Snapshot original slot values (both rooted and dependent) before classification.
    std::vector<HeldFlip> orig_flips;
    for (const SurfaceTask &tk : tasks) {
        const HeldRoot &root = plan.roots[static_cast<std::size_t>(tk.surface)];
        for (const HeldRootSlot &sl : root.slots)
            orig_flips.push_back(HeldFlip{sl.slot, host.branch(sl.slot), sl.in_rhs, {}, {}});
    }
    std::vector<double> orig_dep_vals;
    orig_dep_vals.reserve(plan.dependents.size());
    for (const HeldDependent &dep : plan.dependents)
        orig_dep_vals.push_back(host.branch(dep.slot));

    std::vector<int> chosen_side(m, 0);
    std::vector<bool> chosen_parked(m, false);
    std::vector<bool> chosen_d13(m, false);
    std::vector<bool> chosen_coupled(m, false);
    std::vector<bool> chosen_parked_cascade(m, false);
    std::vector<bool> chosen_flow_jumps(m, false);
    std::vector<std::vector<int>> chosen_scc_peers(m);
    std::vector<double> f(static_cast<std::size_t>(n), 0.0);
    std::vector<double> f_scale(static_cast<std::size_t>(n), 0.0);
    std::vector<std::size_t> f_terms(static_cast<std::size_t>(n), 0);

    // Checks whether two flow vectors differ beyond rounding in any species.
    auto flows_differ = [&](const std::vector<double> &fa, const std::vector<double> &fb) {
        for (int i = 0; i < n; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            if (!std::isfinite(fa[ui]) || !std::isfinite(fb[ui]))
                return true;
            crossing::Sum d;
            d.value = fa[ui] - fb[ui];
            d.scale = std::fabs(fa[ui]) + std::fabs(fb[ui]);
            d.terms = (fa[ui] != 0.0 ? 1 : 0) + (fb[ui] != 0.0 ? 1 : 0);
            if (!crossing::zero_to_within_rounding(d))
                return true;
        }
        return false;
    };

    // Second-order parked cascade probe (e.g. `parked_zero_window` where a bend
    // `q - A > 0` flips at t*, leaving B == 0 with B' = 0 and B'' = kp*a*q > 0).
    // Returns +1 / -1 if the flow strictly carries the parked surface off 0 at
    // (t + δ, x + δ·f), else 0.
    auto second_order_exit = [&](const SurfaceTask &tk, const std::vector<double> &f_now) -> int {
        if (!allow_second_order_cascade || !tk.exact_on || tk.from_hit)
            return 0;
        bool any_moving = false;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(f_now[static_cast<std::size_t>(i)]))
                return 0;
            if (f_now[static_cast<std::size_t>(i)] != 0.0)
                any_moving = true;
        }
        if (!any_moving)
            return 0;
        const double delta = 1e-7 * std::max(1.0, std::fabs(t));
        std::vector<double> x_ahead(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
            x_ahead[static_cast<std::size_t>(i)] =
                x[i] + delta * f_now[static_cast<std::size_t>(i)];
        std::vector<double> fa(static_cast<std::size_t>(n), 0.0);
        std::vector<double> fas(static_cast<std::size_t>(n), 0.0);
        std::vector<std::size_t> fat(static_cast<std::size_t>(n), 0);
        integ.flows_with_scale(t + delta, x_ahead.data(), fa.data(), fas.data(), fat.data());
        if (!all_finite(fa))
            return 0;
        std::vector<int> sp_a;
        std::vector<double> gx_a;
        double gt_a = 0.0;
        host.eval_root_grad(tk.surface, t + delta, x_ahead.data(), sp_a, gx_a, gt_a);
        const crossing::Sum gd_a = (!sp_a.empty() || gt_a != 0.0)
                                       ? sparse_gdot(sp_a, gx_a, gt_a, fa, fas, fat)
                                       : crossing::Sum{};
        if (!std::isfinite(gd_a.value) || !std::isfinite(gd_a.scale))
            return 0;
        return crossing::sign_beyond_rounding(gd_a);
    };

    // Normal speed dg/dt along flow f: exact sparse dot product when g_x / g_t
    // are known, or directional derivative along (t + h, x + h*f) for symbols
    // without symbolic partials (such as SBML `rateOf(S)`).
    auto task_gdot = [&](const SurfaceTask &tk, const std::vector<double> &fv,
                         const std::vector<double> &fs, const std::vector<std::size_t> &ft) {
        if (!tk.sp.empty() || tk.gt != 0.0)
            return sparse_gdot(tk.sp, tk.gx, tk.gt, fv, fs, ft);
        const double h = 1e-7 * std::max(1.0, std::fabs(t));
        std::vector<double> xp(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
            xp[static_cast<std::size_t>(i)] = x[i] + h * fv[static_cast<std::size_t>(i)];
        const double g0 = host.eval_root(tk.surface, t, x);
        const double g1 = host.eval_root(tk.surface, t + h, xp.data());
        const double rate = (std::isfinite(g0) && std::isfinite(g1)) ? (g1 - g0) / h : 0.0;
        crossing::Sum s;
        s.value = rate;
        s.scale = std::fabs(rate);
        s.terms = rate != 0.0 ? 1 : 0;
        return s;
    };

    auto sum_finite = [](const std::vector<double> &fv, const crossing::Sum &gd) {
        return std::isfinite(gd.value) && std::isfinite(gd.scale) && all_finite(fv);
    };

    // Track which task (if any) requested a one-sided surface limit so we can
    // recompute it cleanly on the final settled branches if multiple surfaces flip.
    int limit_task_idx = -1;

    // Process SCCs in topological order (dependencies first).
    for (const std::vector<std::size_t> &comp : sccs) {
        if (comp.size() == 1) {
            const std::size_t idx = comp[0];
            const SurfaceTask &tk = tasks[idx];
            const HeldRoot &root = plan.roots[static_cast<std::size_t>(tk.surface)];
            std::vector<int> slot_ids;
            for (const HeldRootSlot &sl : root.slots)
                slot_ids.push_back(sl.slot);

            auto eval_side = [&](int side, std::vector<double> &f_out, std::vector<double> &fs_out,
                                 std::vector<std::size_t> &ft_out, bool &used_lim) {
                std::vector<HeldFlip> fl;
                set_surface_side(tk, side, fl);
                host.flip(fl);
                bool dep_rhs = false;
                host.update_dependents(t, x, dep_rhs);
                integ.parameters_changed();
                flows_on_side(integ, t, x, n, tk.sp, tk.gx, side, tk.exact_on, f_out, fs_out,
                              ft_out, used_lim);
                return task_gdot(tk, f_out, fs_out, ft_out);
            };

            if (tk.two_sided) {
                const int w_side = tk.written_side;
                const int o_side = -w_side;
                std::vector<double> f_w(static_cast<std::size_t>(n)),
                    fs_w(static_cast<std::size_t>(n));
                std::vector<std::size_t> ft_w(static_cast<std::size_t>(n));
                bool lim_w = false;
                const crossing::Sum gdot_w = eval_side(w_side, f_w, fs_w, ft_w, lim_w);

                std::vector<double> f_o(static_cast<std::size_t>(n)),
                    fs_o(static_cast<std::size_t>(n));
                std::vector<std::size_t> ft_o(static_cast<std::size_t>(n));
                bool lim_o = false;
                const crossing::Sum gdot_o = eval_side(o_side, f_o, fs_o, ft_o, lim_o);

                const bool w_ok = sum_finite(f_w, gdot_w);
                const bool o_ok = sum_finite(f_o, gdot_o);
                if (!w_ok) {
                    // Written branch is non-finite on the surface: pick W so
                    // check_flows raises D8's solver.branch_not_finite rather
                    // than misclassifying NaN as a slide.
                    chosen_side[idx] = w_side;
                } else if (!o_ok) {
                    const int w_sgn = w_side * crossing::sign_beyond_rounding(gdot_w);
                    chosen_side[idx] = (w_sgn < 0) ? o_side : w_side;
                    if (chosen_side[idx] == w_side && lim_w) {
                        limit_f = f_w;
                        has_limit = true;
                        limit_task_idx = static_cast<int>(idx);
                    }
                } else {
                    chosen_flow_jumps[idx] = flows_differ(f_w, f_o);
                    crossing::OnSurface on;
                    on.written = w_side;
                    on.other = o_side;
                    on.written_side = w_side;
                    on.written_speed = gdot_w;
                    on.other_speed = gdot_o;
                    const crossing::Side res = crossing::side_on_surface(on);
                    if (res.motion == crossing::Motion::Slides) {
                        host.refuse_slide(t, slot_ids);
                    }
                    chosen_side[idx] = res.branch;
                    chosen_parked[idx] = (res.motion == crossing::Motion::Parks);
                    chosen_d13[idx] = res.more_than_one_solution;
                    // If this was a parked exit where both speeds still read 0 right at
                    // t_exit, follow the side it strictly exited onto.
                    if (res.motion == crossing::Motion::Parks && tk.parked_exit_side != 0) {
                        chosen_side[idx] = tk.parked_exit_side;
                        chosen_parked[idx] = false;
                    } else if (res.motion == crossing::Motion::Parks && !tk.from_hit &&
                               allow_second_order_cascade) {
                        // eval_side(o_side) left the model on o_side; ensure
                        // second_order_exit evaluates on chosen_side[idx].
                        if (chosen_side[idx] != o_side) {
                            std::vector<HeldFlip> back;
                            set_surface_side(tk, chosen_side[idx], back);
                            host.flip(back);
                            bool dep_rhs = false;
                            host.update_dependents(t, x, dep_rhs);
                            integ.parameters_changed();
                        }
                        const std::vector<double> &f_pick =
                            (chosen_side[idx] == w_side) ? f_w : f_o;
                        const int s2 = second_order_exit(tk, f_pick);
                        if (s2 != 0 && s2 != chosen_side[idx]) {
                            chosen_side[idx] = s2;
                            chosen_parked[idx] = false;
                            chosen_parked_cascade[idx] = true;
                        }
                    } else if (res.motion != crossing::Motion::Parks && !tk.from_hit &&
                               tk.exact_on && allow_second_order_cascade) {
                        chosen_parked_cascade[idx] = true;
                    }
                    if (!chosen_parked[idx]) {
                        if (chosen_side[idx] == w_side && lim_w) {
                            limit_f = f_w;
                            has_limit = true;
                            limit_task_idx = static_cast<int>(idx);
                        } else if (chosen_side[idx] == o_side && lim_o) {
                            limit_f = f_o;
                            has_limit = true;
                            limit_task_idx = static_cast<int>(idx);
                        }
                    }
                }
            } else {
                // 3-state surface (Eq, Ne, Sgn, or mixed Gt/Ge on same surface).
                std::vector<double> f_0(static_cast<std::size_t>(n)),
                    fs_0(static_cast<std::size_t>(n));
                std::vector<std::size_t> ft_0(static_cast<std::size_t>(n));
                bool lim_0 = false;
                const crossing::Sum gdot_0 = eval_side(0, f_0, fs_0, ft_0, lim_0);
                if (!sum_finite(f_0, gdot_0)) {
                    chosen_side[idx] = 0;
                } else {
                    const int s0 = crossing::sign_beyond_rounding(gdot_0);
                    if (s0 == 0) {
                        if (tk.parked_exit_side != 0) {
                            chosen_side[idx] = tk.parked_exit_side;
                            chosen_parked[idx] = false;
                        } else {
                            const int s2 = second_order_exit(tk, f_0);
                            if (s2 != 0) {
                                chosen_side[idx] = s2;
                                chosen_parked[idx] = false;
                                chosen_parked_cascade[idx] = true;
                            } else {
                                chosen_side[idx] = 0;
                                chosen_parked[idx] = true;
                            }
                        }
                        if (chosen_side[idx] != 0) {
                            std::vector<double> f_t(static_cast<std::size_t>(n)),
                                fs_t(static_cast<std::size_t>(n));
                            std::vector<std::size_t> ft_t(static_cast<std::size_t>(n));
                            bool lim_t = false;
                            eval_side(chosen_side[idx], f_t, fs_t, ft_t, lim_t);
                            chosen_flow_jumps[idx] = flows_differ(f_0, f_t);
                        } else {
                            // Check whether either off-surface branch differs from f_0
                            // (for surface-start sensitivity refusal on Eq/Ne/Sgn).
                            std::vector<double> f_p(static_cast<std::size_t>(n)),
                                fs_p(static_cast<std::size_t>(n));
                            std::vector<std::size_t> ft_p(static_cast<std::size_t>(n));
                            bool lim_p = false;
                            eval_side(+1, f_p, fs_p, ft_p, lim_p);
                            chosen_flow_jumps[idx] = flows_differ(f_0, f_p);
                            if (!chosen_flow_jumps[idx]) {
                                eval_side(-1, f_p, fs_p, ft_p, lim_p);
                                chosen_flow_jumps[idx] = flows_differ(f_0, f_p);
                            }
                        }
                    } else {
                        const int target_side = s0 > 0 ? +1 : -1;
                        std::vector<double> f_t(static_cast<std::size_t>(n)),
                            fs_t(static_cast<std::size_t>(n));
                        std::vector<std::size_t> ft_t(static_cast<std::size_t>(n));
                        bool lim_t = false;
                        const crossing::Sum gdot_t = eval_side(target_side, f_t, fs_t, ft_t, lim_t);
                        if (sum_finite(f_t, gdot_t)) {
                            const int st = crossing::sign_beyond_rounding(gdot_t);
                            if (st * target_side < 0) {
                                host.refuse_slide(t, slot_ids);
                            }
                        }
                        chosen_flow_jumps[idx] = flows_differ(f_0, f_t);
                        chosen_side[idx] = target_side;
                        chosen_parked[idx] = false;
                        if (!tk.from_hit && tk.exact_on && allow_second_order_cascade)
                            chosen_parked_cascade[idx] = true;
                        if (lim_t) {
                            limit_f = f_t;
                            has_limit = true;
                            limit_task_idx = static_cast<int>(idx);
                        }
                    }
                }
            }
            // Leave this single surface at its chosen side before continuing.
            std::vector<HeldFlip> apply;
            set_surface_side(tk, chosen_side[idx], apply);
            host.flip(apply);
            bool dep_rhs = false;
            host.update_dependents(t, x, dep_rhs);
            integ.parameters_changed();
            continue;
        }

        // Coupled component of size k >= 2 (G9 joint classification, D16).
        const std::size_t k = comp.size();
        if (k > 8) {
            throw std::runtime_error(
                "run_held: too many coupled state switches on their surfaces at one instant (" +
                std::to_string(k) + " > 8)");
        }
        std::vector<int> all_slots;
        for (std::size_t idx : comp) {
            const HeldRoot &root = plan.roots[static_cast<std::size_t>(tasks[idx].surface)];
            for (const HeldRootSlot &sl : root.slots)
                all_slots.push_back(sl.slot);
        }

        // Candidate sides per surface in the component: {-1, +1} for two-sided,
        // {-1, 0, +1} for 3-state.
        std::vector<std::vector<int>> choices(k);
        std::size_t total_combos = 1;
        for (std::size_t p = 0; p < k; ++p) {
            if (tasks[comp[p]].two_sided) {
                choices[p] = {-1, +1};
            } else {
                choices[p] = {-1, 0, +1};
            }
            total_combos *= choices[p].size();
        }

        std::vector<std::vector<int>> valid;
        std::vector<std::vector<int>> valid_sgs;
        std::vector<std::vector<int>> nonfinite_assigns;
        std::vector<int> written_vec(k);
        for (std::size_t p = 0; p < k; ++p)
            written_vec[p] = tasks[comp[p]].written_side;

        std::vector<int> assign(k, 0);
        std::vector<int> assign_sg(k, 0);
        for (std::size_t mask = 0; mask < total_combos; ++mask) {
            std::size_t tmp = mask;
            std::vector<HeldFlip> fl;
            for (std::size_t p = 0; p < k; ++p) {
                const auto &ch = choices[p];
                assign[p] = ch[tmp % ch.size()];
                tmp /= ch.size();
                set_surface_side(tasks[comp[p]], assign[p], fl);
            }
            host.flip(fl);
            bool dep_rhs = false;
            host.update_dependents(t, x, dep_rhs);
            integ.parameters_changed();
            integ.flows_with_scale(t, x, f.data(), f_scale.data(), f_terms.data());

            if (!all_finite(f)) {
                nonfinite_assigns.push_back(assign);
                continue;
            }
            bool ok = true;
            bool any_nan = false;
            for (std::size_t p = 0; p < k; ++p) {
                const SurfaceTask &tk = tasks[comp[p]];
                const crossing::Sum gd = task_gdot(tk, f, f_scale, f_terms);
                if (!std::isfinite(gd.value) || !std::isfinite(gd.scale)) {
                    any_nan = true;
                    ok = false;
                    break;
                }
                const int sg = crossing::sign_beyond_rounding(gd);
                assign_sg[p] = sg;
                if (assign[p] == 0) {
                    if (sg != 0) {
                        ok = false;
                        break;
                    }
                } else if (!tk.two_sided) {
                    if (assign[p] * sg <= 0) {
                        ok = false;
                        break;
                    }
                } else if (assign[p] * sg < 0) {
                    ok = false;
                    break;
                }
            }
            if (any_nan) {
                nonfinite_assigns.push_back(assign);
            } else if (ok) {
                valid.push_back(assign);
                valid_sgs.push_back(assign_sg);
            }
        }

        std::vector<int> pick;
        std::vector<int> pick_sgs;
        if (valid.empty()) {
            if (!nonfinite_assigns.empty()) {
                // Defer non-finite branch refusal to check_flows (D8) rather
                // than misreporting a sliding mode.
                auto it =
                    std::find(nonfinite_assigns.begin(), nonfinite_assigns.end(), written_vec);
                pick = (it != nonfinite_assigns.end()) ? *it : nonfinite_assigns[0];
            } else {
                host.refuse_slide(t, all_slots);
            }
        } else if (valid.size() == 1) {
            pick = valid[0];
            pick_sgs = valid_sgs[0];
        } else {
            // Multiple valid solutions: D13 allows W if W itself is valid;
            // otherwise filter out parked-on-O solutions where W also holds
            // (G9 case 5), and refuse with solver.branch_not_unique if still
            // ambiguous (D16, joint_corner).
            auto it = std::find(valid.begin(), valid.end(), written_vec);
            if (it != valid.end()) {
                const auto vi = static_cast<std::size_t>(it - valid.begin());
                pick = valid[vi];
                pick_sgs = valid_sgs[vi];
            } else {
                std::vector<std::size_t> preferred;
                for (std::size_t vi = 0; vi < valid.size(); ++vi) {
                    bool prefers_w_on_park = true;
                    for (std::size_t p = 0; p < k; ++p) {
                        if (valid_sgs[vi][p] == 0 && valid[vi][p] != written_vec[p]) {
                            prefers_w_on_park = false;
                            break;
                        }
                    }
                    if (prefers_w_on_park)
                        preferred.push_back(vi);
                }
                if (preferred.size() == 1) {
                    pick = valid[preferred[0]];
                    pick_sgs = valid_sgs[preferred[0]];
                } else {
                    host.refuse_branch_not_unique(t, all_slots);
                }
            }
        }
        std::vector<HeldFlip> apply;
        for (std::size_t p = 0; p < k; ++p) {
            const std::size_t idx = comp[p];
            chosen_side[idx] = pick[p];
            chosen_coupled[idx] = true;
            chosen_flow_jumps[idx] = true;
            if (p < pick_sgs.size() && pick_sgs[p] == 0)
                chosen_parked[idx] = true;
            for (std::size_t q = 0; q < k; ++q) {
                if (q != p)
                    chosen_scc_peers[idx].push_back(tasks[comp[q]].surface);
            }
            set_surface_side(tasks[idx], pick[p], apply);
        }
        host.flip(apply);
        bool dep_rhs = false;
        host.update_dependents(t, x, dep_rhs);
        integ.parameters_changed();
    }

    // Check which slots actually changed compared to before classification.
    bool any_changed = false;
    std::vector<HeldFlip> final_flips;
    std::size_t oi = 0;
    for (std::size_t idx = 0; idx < m; ++idx) {
        const SurfaceTask &tk = tasks[idx];
        const HeldRoot &root = plan.roots[static_cast<std::size_t>(tk.surface)];
        bool surf_flipped = false;
        bool surf_has_rhs_jump = false;
        bool surf_rhs_jump_flipped = false;
        for (std::size_t j = 0; j < root.slots.size(); ++j) {
            const double nv = chosen_side[idx] < 0
                                  ? tk.v_neg[j]
                                  : (chosen_side[idx] > 0 ? tk.v_pos[j] : tk.v_zero[j]);
            const double ov = orig_flips[oi++].value;
            const bool diff = !(nv == ov || (std::isnan(nv) && std::isnan(ov)));
            if (root.slots[j].in_rhs && root.slots[j].is_jump)
                surf_has_rhs_jump = true;
            if (diff) {
                any_changed = true;
                surf_flipped = true;
                if (root.slots[j].in_rhs) {
                    rhs_changed = true;
                    if (root.slots[j].is_jump)
                        surf_rhs_jump_flipped = true;
                }
            }
            final_flips.push_back(HeldFlip{root.slots[j].slot, nv, root.slots[j].in_rhs, {}, {}});
        }
        if (settled_out != nullptr) {
            SettledSurface ss;
            ss.surface = tk.surface;
            ss.exact_on = tk.exact_on;
            ss.from_hit = tk.from_hit;
            ss.from_parked_cascade = chosen_parked_cascade[idx];
            ss.flipped = surf_flipped;
            ss.has_rhs_jump = surf_has_rhs_jump;
            ss.rhs_jump_flipped = surf_rhs_jump_flipped;
            ss.parked = chosen_parked[idx];
            ss.more_than_one_solution = chosen_d13[idx];
            ss.was_coupled = chosen_coupled[idx];
            ss.flow_jumps_on_surface = chosen_flow_jumps[idx];
            ss.chosen_side = chosen_side[idx];
            ss.sp = tk.sp;
            ss.gx = tk.gx;
            ss.gt = tk.gt;
            ss.scc_surfaces = chosen_scc_peers[idx];
            settled_out->push_back(std::move(ss));
        }
    }
    host.flip(final_flips);
    bool dep_rhs = false;
    host.update_dependents(t, x, dep_rhs);
    for (std::size_t k = 0; k < plan.dependents.size(); ++k) {
        const double nv = host.branch(plan.dependents[k].slot);
        const double ov = orig_dep_vals[k];
        if (!(nv == ov || (std::isnan(nv) && std::isnan(ov)))) {
            any_changed = true;
            if (plan.dependents[k].in_rhs)
                rhs_changed = true;
        }
    }
    integ.parameters_changed();
    // If multiple surfaces were classified together and an earlier surface
    // captured a one-sided limit, recompute it on the final settled branches so
    // it never carries stale flows from another surface's old branch.
    if (has_limit && limit_task_idx >= 0 && m > 1) {
        const SurfaceTask &ltk = tasks[static_cast<std::size_t>(limit_task_idx)];
        bool recomputed = false;
        flows_on_side(integ, t, x, n, ltk.sp, ltk.gx,
                      chosen_side[static_cast<std::size_t>(limit_task_idx)], ltk.exact_on, limit_f,
                      f_scale, f_terms, recomputed);
        has_limit = recomputed;
    }
    return any_changed;
}

// Tells a surface's residual moved by another switch's flip, as `floor((t %
// 24)/6)`'s is from 4 to 0 where `t % 24` starts again, from one that stands
// where it did to within the rounding of the instant's place (G7's band).
class ResidualMove {
  public:
    ResidualMove(Integrator &integ, Host &host, double t, const double *x)
        : integ_(integ), host_(host), t_(t), x_(x) {}

    // How far apart two readings of surface `r` may be with no flip between.
    double band(int r, double u0, double u1) {
        const double size = std::fabs(u0) + std::fabs(u1);
        return kHeldRootTolUlps * std::numeric_limits<double>::epsilon() *
               (size + speed(r) * std::fabs(t_));
    }

    bool moved(int r, double u0, double u1) {
        if (u0 == u1 || (std::isnan(u0) && std::isnan(u1)))
            return false;
        if (!std::isfinite(u0) || !std::isfinite(u1))
            return true;
        return std::fabs(u1 - u0) > band(r, u0, u1);
    }

    // |g_x|·|f| + |g_t| on the branches now set.
    double speed(int r) {
        const auto un = static_cast<std::size_t>(integ_.size());
        std::vector<double> f(un, 0.0);
        std::vector<double> scale(un, 0.0);
        std::vector<std::size_t> terms(un, 0);
        integ_.flows_with_scale(t_, x_, f.data(), scale.data(), terms.data());
        std::vector<int> sp;
        std::vector<double> gx;
        double gt = 0.0;
        host_.eval_root_grad(r, t_, x_, sp, gx, gt);
        double v = std::fabs(gt);
        for (std::size_t k = 0; k < sp.size(); ++k)
            v += std::fabs(gx[k] * f[static_cast<std::size_t>(sp[k])]);
        return std::isfinite(v) ? v : 0.0;
    }

  private:
    Integrator &integ_;
    Host &host_;
    double t_;
    const double *x_;
};

// Which of `tasks` read a slot of another of them, so that its flip can move
// their residual, or turn it at a kink as `abs(X - q)`'s turns at 0: held back
// until that one is on its side. Two that read each other are left to be
// classified together.
std::vector<bool> readers_of_tasks(const HeldPlan &plan, const std::vector<SurfaceTask> &tasks) {
    std::vector<bool> held_back(tasks.size(), false);
    if (tasks.size() < 2)
        return held_back;
    std::map<int, std::size_t> task_of_slot;
    for (std::size_t k = 0; k < tasks.size(); ++k)
        for (const HeldRootSlot &sl : plan.roots[static_cast<std::size_t>(tasks[k].surface)].slots)
            task_of_slot[sl.slot] = k;
    std::vector<std::set<std::size_t>> reads(tasks.size());
    for (std::size_t k = 0; k < tasks.size(); ++k)
        for (const int slot : plan.roots[static_cast<std::size_t>(tasks[k].surface)].reads_slots) {
            const auto it = task_of_slot.find(slot);
            if (it != task_of_slot.end())
                reads[k].insert(it->second);
        }
    for (std::size_t a = 0; a < tasks.size(); ++a)
        for (const std::size_t b : reads[a])
            if (reads[b].count(a) == 0)
                held_back[a] = true;
    return held_back;
}

// Re-evaluates all rooted surfaces after a flip (or at the start of the run):
// off-surface roots whose slots no longer match `u` update immediately; roots
// sitting exactly on a surface are collected and classified by G9. A surface
// whose residual another's flip moves is read again where it then stands (G7
// step 4): `u_arrived`, where given, holds the residuals before the scheduled
// flips already made at this instant.
bool settle_roots(Integrator &integ, Host &host, const HeldPlan &plan, double t, const double *x,
                  const std::vector<RootHit> &hits, bool &rhs_changed, bool &root_changed,
                  std::vector<double> &limit_f, bool &has_limit,
                  bool allow_second_order_cascade = false, RootSettleInfo *info_out = nullptr,
                  const std::vector<double> *u_arrived = nullptr) {
    rhs_changed = false;
    root_changed = false;
    has_limit = false;
    const int nr = host.n_roots();
    if (nr == 0)
        return false;

    // Snapshot initial values of all rooted slots before any flips when callers
    // need exact before/after flip lists for sensitivity jumps (issue #2055).
    std::map<int, double> slot_orig;
    std::map<int, int> slot_surface;
    std::map<int, bool> slot_in_rhs;
    std::map<int, bool> slot_is_jump;
    if (info_out != nullptr) {
        info_out->surfaces.clear();
        info_out->changed_flips.clear();
        info_out->changed_old.clear();
        info_out->changed_surface.clear();
        info_out->moved_off.clear();
        info_out->moved_onto.clear();
        for (int r = 0; r < nr; ++r) {
            const HeldRoot &root = plan.roots[static_cast<std::size_t>(r)];
            for (const HeldRootSlot &sl : root.slots) {
                if (slot_orig.find(sl.slot) == slot_orig.end()) {
                    slot_orig[sl.slot] = host.branch(sl.slot);
                    slot_surface[sl.slot] = r;
                    slot_in_rhs[sl.slot] = sl.in_rhs;
                    slot_is_jump[sl.slot] = sl.is_jump;
                }
            }
        }
    }

    std::vector<bool> hit_surface(static_cast<std::size_t>(nr), false);
    std::vector<SurfaceTask> tasks;
    // Each surface's residual now, and where its side was last read.
    std::vector<double> u_now;
    host.eval_roots(t, x, u_now);
    std::vector<double> u_read = u_arrived != nullptr ? *u_arrived : u_now;
    ResidualMove move(integ, host, t, x);

    // 1. Add every surface reported by the integrator's RootHit list.
    for (const RootHit &h : hits) {
        if (h.grazing_near_miss)
            continue;
        if (h.surface < 0 || h.surface >= nr || hit_surface[static_cast<std::size_t>(h.surface)])
            continue;
        const auto ur = static_cast<std::size_t>(h.surface);
        const double u = u_now[ur];
        if (move.moved(h.surface, u_read[ur], u)) {
            if (info_out != nullptr)
                info_out->moved_off.push_back(h.surface);
            continue;
        }
        hit_surface[ur] = true;
        const HeldRoot &root = plan.roots[ur];
        SurfaceTask tk;
        tk.surface = h.surface;
        tk.from_hit = true;
        if (root.surface_kind == HeldSurfaceKind::Zero) {
            tk.boundary = 0.0;
            tk.exact_on = (u == 0.0);
            if (h.parked_exit && u != 0.0) {
                tk.parked_exit_side = u > 0.0 ? +1 : -1;
            }
        } else {
            const double scale = host.eval_roundn_scale(h.surface, 0, t, x);
            double lo = 0.0, hi = 0.0;
            cell_bounds_of(root, host.branch(root.slots[0].slot), scale, lo, hi);
            if (h.boundary < 0 && std::isfinite(lo)) {
                tk.boundary = lo;
            } else if (h.boundary > 0 && std::isfinite(hi)) {
                tk.boundary = hi;
            } else {
                double bv = 0.0;
                tk.boundary = on_exact_surface(root, u, bv) ? bv : std::round(u);
            }
            tk.exact_on = (u == tk.boundary);
        }
        tasks.push_back(std::move(tk));
    }

    // 2. Check all other rooted surfaces: any sitting exactly on a surface
    //    joins `tasks` (e.g., a parked switch when a time switch or another
    //    root flips); any off-surface switch whose slot disagrees with `u`
    //    (e.g., `mod_state`'s `X % 1 < 0.5` after `b_mod` flipped) updates.
    bool any_changed = false;
    std::set<int> direct_changed_slots;
    auto sweep_others = [&]() {
        // A flip here can move another surface's residual in turn.
        for (int sweep = 0; sweep <= nr; ++sweep) {
            for (int r = 0; r < nr; ++r) {
                const auto ur = static_cast<std::size_t>(r);
                if (!hit_surface[ur] || !move.moved(r, u_read[ur], u_now[ur]))
                    continue;
                hit_surface[ur] = false;
                tasks.erase(std::remove_if(tasks.begin(), tasks.end(),
                                           [&](const SurfaceTask &tk) { return tk.surface == r; }),
                            tasks.end());
                if (info_out != nullptr) {
                    info_out->moved_off.push_back(r);
                    std::vector<int> &onto = info_out->moved_onto;
                    onto.erase(std::remove(onto.begin(), onto.end(), r), onto.end());
                }
            }
            std::vector<HeldFlip> direct_flips;
            for (int r = 0; r < nr; ++r) {
                const auto ur = static_cast<std::size_t>(r);
                if (hit_surface[ur])
                    continue;
                const HeldRoot &root = plan.roots[ur];
                const double u = u_now[ur];
                double bv = 0.0;
                const bool exact = on_exact_surface(root, u, bv);
                // One another's flip moved onto a surface may stand beside it
                // by the rounding of the instant's place, where the flow takes
                // it across; one that stands still is on the side it is read on.
                const bool onto = move.moved(r, u_read[ur], u) &&
                                  (exact || (nearest_surface(root, u, bv) && move.speed(r) > 0.0 &&
                                             std::fabs(u - bv) <= move.band(r, u, bv)));
                u_read[ur] = u;
                if (exact || onto) {
                    hit_surface[ur] = true;
                    SurfaceTask tk;
                    tk.surface = r;
                    tk.boundary = bv;
                    tk.exact_on = exact;
                    tk.from_hit = false;
                    tasks.push_back(std::move(tk));
                    if (onto) {
                        for (const HeldRootSlot &sl : root.slots)
                            direct_changed_slots.insert(sl.slot);
                        if (info_out != nullptr)
                            info_out->moved_onto.push_back(r);
                    }
                    continue;
                }
                for (std::size_t j = 0; j < root.slots.size(); ++j) {
                    const HeldRootSlot &sl = root.slots[j];
                    const double scale = host.eval_roundn_scale(r, static_cast<int>(j), t, x);
                    const double want = slot_value_at(sl, u, scale);
                    const double cur = host.branch(sl.slot);
                    if (!(want == cur || (std::isnan(want) && std::isnan(cur)))) {
                        direct_flips.push_back(HeldFlip{sl.slot, want, sl.in_rhs, {}, {}});
                        direct_changed_slots.insert(sl.slot);
                        any_changed = true;
                        root_changed = true;
                        if (sl.in_rhs)
                            rhs_changed = true;
                    }
                }
            }
            if (direct_flips.empty())
                break;
            host.flip(direct_flips);
            bool dep_rhs = false;
            if (host.update_dependents(t, x, dep_rhs)) {
                any_changed = true;
                rhs_changed = rhs_changed || dep_rhs;
            }
            integ.parameters_changed();
            host.eval_roots(t, x, u_now);
        }
    };

    sweep_others();

    if (!tasks.empty()) {
        // A root flip (e.g. mod_state's `b_mod`) can move another root's
        // residual (`0.5 - (X - b_mod)`); iterate until no new roots flip.
        for (int pass = 0; pass <= nr && !tasks.empty(); ++pass) {
            bool cls_rhs = false;
            std::vector<double> lim_pass;
            bool has_lim_pass = false;
            const bool cascade_ok = allow_second_order_cascade || pass > 0;
            const std::vector<bool> held_back = readers_of_tasks(plan, tasks);
            std::vector<SurfaceTask> later;
            if (std::find(held_back.begin(), held_back.end(), true) != held_back.end()) {
                std::vector<SurfaceTask> first;
                for (std::size_t k = 0; k < tasks.size(); ++k)
                    (held_back[k] ? later : first).push_back(std::move(tasks[k]));
                tasks = std::move(first);
            }
            const bool cls_changed =
                classify_surfaces(integ, host, plan, t, x, tasks, cls_rhs, lim_pass, has_lim_pass,
                                  cascade_ok, info_out != nullptr ? &info_out->surfaces : nullptr);
            any_changed = any_changed || cls_changed;
            rhs_changed = rhs_changed || cls_rhs;
            if (cls_changed)
                root_changed = true;
            if (has_lim_pass) {
                limit_f = std::move(lim_pass);
                has_limit = true;
            } else if (pass > 0 && cls_rhs) {
                // A later cascade pass flipped an RHS slot without producing a
                // fresh limit, invalidating any earlier pass's limit vector.
                has_limit = false;
            }
            if (!cls_changed && later.empty())
                break;
            tasks = std::move(later);
            host.eval_roots(t, x, u_now);
            sweep_others();
        }
    }

    if (info_out != nullptr) {
        for (const auto &[slot_id, ov] : slot_orig) {
            const double nv = host.branch(slot_id);
            if (!(nv == ov || (std::isnan(nv) && std::isnan(ov)))) {
                info_out->changed_flips.push_back(
                    HeldFlip{slot_id, nv, slot_in_rhs[slot_id], {}, {}});
                info_out->changed_old.push_back(ov);
                // Direct off-surface cascade flips (e.g. `mod_state`'s inner
                // comparison after `b_mod` stepped) carry surface = -1 so they
                // inherit the driving crossing's τ.
                const bool is_direct = direct_changed_slots.count(slot_id) > 0;
                info_out->changed_surface.push_back(is_direct ? -1 : slot_surface[slot_id]);
            }
        }
    }

    host.sync_root_cells(t, x);
    return any_changed;
}

// ── Sensitivity helpers for rooted crossings (issue #2055 Part 2) ───────────

// Computes sparse g_x · s_col + g_p[col] using crossing::dot_plus.
crossing::Sum sparse_col_num(const std::vector<int> &sp, const std::vector<double> &gx,
                             const double *s_col, double gp_col) {
    const std::size_t m = sp.size();
    std::vector<double> sv(m);
    for (std::size_t i = 0; i < m; ++i)
        sv[i] = s_col[sp[i]];
    return crossing::dot_plus(gx.data(), sv.data(), m, gp_col);
}

// Whether two τ values agree to within rounding.
bool taus_agree(double a, double b) {
    if (!std::isfinite(a) || !std::isfinite(b))
        return false;
    if (a == b)
        return true;
    crossing::Sum d;
    d.value = a - b;
    d.scale = std::fabs(a) + std::fabs(b);
    d.terms = (a != 0.0 ? 1 : 0) + (b != 0.0 ? 1 : 0);
    return crossing::zero_to_within_rounding(d);
}

const double never_again = std::numeric_limits<double>::infinity();
double just_after(double t) { return std::nextafter(t, never_again); }

bool same_value(double a, double b) { return a == b || (std::isnan(a) && std::isnan(b)); }

// The switches one instant flips, each with its value before and after and how fast its crossing
// moves in every column.
struct FlipsHere {
    std::vector<HeldFlip> before;
    std::vector<HeldFlip> after;
    std::vector<std::vector<double>> speeds;

    void add(const HeldFlip &was, const HeldFlip &is, std::vector<double> speed) {
        before.push_back(was);
        after.push_back(is);
        speeds.push_back(std::move(speed));
    }
};

// What follows the switches that flip at one instant: an event whose trigger reads one, as
// `X > 1 + 0.8*w` reads `w`, or another switch whose argument does. It turns when the switch does,
// not at a crossing of its own, and moves with it in every column. To find out which switch it
// follows, the slots are set each way the switches can stand, at the state before the instant;
// put_back() sets them as the run holds them.
class Followers {
  public:
    // `before` is every slot the instant changed, its events' too, as it was before.
    Followers(Integrator &integ, Host &host, const HeldPlan &plan, double t,
              const std::vector<double> &x, std::vector<HeldFlip> before, FlipsHere flips)
        : integ_(integ), host_(host), plan_(plan), t_(t), x_(x), before_(std::move(before)),
          flips_(std::move(flips)) {
        for (const HeldFlip &fl : before_)
            keep(fl.slot);
        for (const HeldFlip &fl : flips_.after)
            keep(fl.slot);
        for (const HeldDependent &dep : plan_.dependents)
            keep(dep.slot);
        for (const HeldRoot &root : plan_.roots)
            for (const HeldRootSlot &sl : root.slots)
                keep(sl.slot);
        find_rooted();
    }

    // How fast what `turned` tells of moves in every column. Where several switches flip that move
    // apart in one, that is the speed of the switch that turns it, if it is the same one whichever
    // way the column separates them; else the column has no derivative here and is added to
    // `at_a_tie`. None where these switches did not turn it.
    std::optional<std::vector<double>> speed_of(const std::function<bool()> &turned,
                                                std::vector<int> &at_a_tie) {
        const std::size_t n = flips_.after.size();
        if (turned_with(std::vector<char>(n, 0), turned) ||
            !turned_with(std::vector<char>(n, 1), turned))
            return std::nullopt;
        std::vector<double> speed(static_cast<std::size_t>(integ_.columns()), 0.0);
        for (std::size_t j = 0; j < speed.size(); ++j) {
            const std::vector<Group> groups = groups_in(j);
            const std::optional<double> by =
                groups.size() == 1 ? groups.front().first : turned_apart(groups, turned);
            if (by.has_value())
                speed[j] = *by;
            else if (std::find(at_a_tie.begin(), at_a_tie.end(), static_cast<int>(j)) ==
                     at_a_tie.end())
                at_a_tie.push_back(static_cast<int>(j));
        }
        return speed;
    }

    // An event's. `own_crossing` reads its own crossing of its threshold: where the state came to
    // that just as the switch moved it, which of the two fires the event depends on which way a
    // column moves them.
    std::optional<std::vector<double>>
    speed_of_event(int event, double root_tol,
                   const std::function<HeldEventRootTau()> &own_crossing,
                   std::vector<int> &at_a_tie) {
        const auto fires = [&] {
            std::vector<char> truths;
            host_.eval_event_triggers(t_, x_, truths);
            const auto ei = static_cast<std::size_t>(event);
            return ei < truths.size() && truths[ei] != 0;
        };
        std::optional<std::vector<double>> speed = speed_of(fires, at_a_tie);
        if (!speed.has_value())
            return speed;
        stand(std::vector<char>(flips_.after.size(), 0));
        const HeldEventRootTau own = own_crossing();
        if (own.away <= std::max(root_tol, kHeldOrderBand * own.sigma_t))
            for (std::size_t j = 0; j < speed->size(); ++j)
                if (!taus_agree((*speed)[j], own.tau[j]) &&
                    std::find(at_a_tie.begin(), at_a_tie.end(), static_cast<int>(j)) ==
                        at_a_tie.end())
                    at_a_tie.push_back(static_cast<int>(j));
        return speed;
    }

    // `x` is the state after the instant.
    void put_back(const std::vector<double> &x) {
        host_.row_branches(kept_);
        bool in_rhs = false;
        host_.update_dependents(t_, x.data(), in_rhs);
        integ_.parameters_changed();
    }

  private:
    using Group = std::pair<double, std::vector<std::size_t>>; // flips that move together

    void keep(int slot) { kept_.push_back(HeldFlip{slot, host_.branch(slot), true, {}, {}}); }

    // The slots with a surface of their own that follow too: those that are not among the flips
    // and whose argument gives the side they stood on before the instant. It may not for a state
    // at rest on its threshold, whose side the run settled; such a slot stays as it was.
    void find_rooted() {
        host_.row_branches(before_);
        bool in_rhs = false;
        host_.update_dependents(t_, x_.data(), in_rhs);
        for (std::size_t r = 0; r < plan_.roots.size(); ++r)
            for (std::size_t k = 0; k < plan_.roots[r].slots.size(); ++k) {
                const int slot = plan_.roots[r].slots[k].slot;
                if (std::none_of(flips_.after.begin(), flips_.after.end(),
                                 [&](const HeldFlip &fl) { return fl.slot == slot; }))
                    rooted_.push_back({r, k});
            }
        const std::vector<HeldFlip> off = rooted_off();
        rooted_.erase(
            std::remove_if(rooted_.begin(), rooted_.end(),
                           [&](const std::pair<std::size_t, std::size_t> &at) {
                               const int slot = plan_.roots[at.first].slots[at.second].slot;
                               return std::any_of(off.begin(), off.end(), [&](const HeldFlip &fl) {
                                   return fl.slot == slot;
                               });
                           }),
            rooted_.end());
    }

    // Those of them that stand on another side than their argument gives, with that side.
    std::vector<HeldFlip> rooted_off() {
        std::vector<HeldFlip> off;
        if (rooted_.empty())
            return off;
        host_.eval_roots(t_, x_.data(), u_);
        for (const auto &[r, k] : rooted_) {
            const HeldRootSlot &sl = plan_.roots[r].slots[k];
            const double scale =
                host_.eval_roundn_scale(static_cast<int>(r), static_cast<int>(k), t_, x_.data());
            const double side = slot_value_at(sl, u_[r], scale);
            if (!same_value(side, host_.branch(sl.slot)))
                off.push_back(HeldFlip{sl.slot, side, sl.in_rhs, {}, {}});
        }
        return off;
    }

    // Sets every slot as it is with these of the switches flipped.
    void stand(const std::vector<char> &flipped) {
        std::vector<HeldFlip> slots = before_;
        for (std::size_t k = 0; k < flipped.size(); ++k)
            slots.push_back(flipped[k] != 0 ? flips_.after[k] : flips_.before[k]);
        host_.row_branches(slots);
        for (std::size_t pass = 0; pass <= plan_.dependents.size() + rooted_.size(); ++pass) {
            bool in_rhs = false;
            const bool changed = host_.update_dependents(t_, x_.data(), in_rhs);
            const std::vector<HeldFlip> off = rooted_off();
            host_.row_branches(off);
            if (!changed && off.empty())
                break;
        }
        integ_.parameters_changed();
    }

    bool turned_with(const std::vector<char> &flipped, const std::function<bool()> &turned) {
        stand(flipped);
        return turned();
    }

    std::vector<Group> groups_in(std::size_t j) const {
        std::vector<Group> groups;
        for (std::size_t k = 0; k < flips_.speeds.size(); ++k) {
            const double tau = flips_.speeds[k][j];
            const auto same = std::find_if(groups.begin(), groups.end(), [&](const Group &g) {
                return taus_agree(g.first, tau);
            });
            if (same != groups.end())
                same->second.push_back(k);
            else
                groups.push_back({tau, {k}});
        }
        return groups;
    }

    // The speed of the group that turns it, whichever way the column separates them.
    std::optional<double> turned_apart(std::vector<Group> groups,
                                       const std::function<bool()> &turned) {
        if (!std::all_of(groups.begin(), groups.end(),
                         [](const Group &g) { return std::isfinite(g.first); }))
            return std::nullopt;
        std::sort(groups.begin(), groups.end());
        const std::optional<double> up = turned_by(groups, turned);
        std::reverse(groups.begin(), groups.end());
        return up == turned_by(groups, turned) ? up : std::nullopt;
    }

    // The speed of the group whose flip turns it, when they flip in this order; none if several do.
    std::optional<double> turned_by(const std::vector<Group> &groups,
                                    const std::function<bool()> &turned) {
        std::optional<double> by;
        std::vector<char> so_far(flips_.after.size(), 0);
        bool was = false;
        for (const auto &[tau, members] : groups) {
            for (const std::size_t k : members)
                so_far[k] = 1;
            const bool now = turned_with(so_far, turned);
            if (now && !was) {
                if (by.has_value())
                    return std::nullopt;
                by = tau;
            }
            was = now;
        }
        return by;
    }

    Integrator &integ_;
    Host &host_;
    const HeldPlan &plan_;
    const double t_;
    const std::vector<double> &x_;
    const std::vector<HeldFlip> before_;
    const FlipsHere flips_;
    std::vector<HeldFlip> kept_;                              // as the run holds them
    std::vector<std::pair<std::size_t, std::size_t>> rooted_; // surface, and which of its slots
    std::vector<double> u_;
};

// Per-surface crossing-time information computed BEFORE flipping at a crossing.
struct RootTauInfo {
    int surface = -1;
    bool has_rhs_jump = false;
    bool reads_state = true;
    bool grazing = false;
    bool grazing_near_miss = false;
    double sigma_t = 0.0; // location uncertainty tol_g / |gdot_before|
    std::vector<int> sp;
    std::vector<double> gx;
    double gt = 0.0;
    std::vector<double> tau; // size nc; NaN for moving columns at a grazing jump
};

// Evaluates g_x, g_t, g_p, gdot_before, checks exact & curvature/cubic-touch
// grazing (#2055 comment 2 items 1 & 3), and computes τ = -(g_p + g_x·s⁻)/ġ⁻.
RootTauInfo compute_root_tau(Integrator &integ, Host &host, const HeldPlan &plan, int surface,
                             bool grazing_near_miss, double t, double t_span, const double *x,
                             const std::vector<double> &s_before,
                             const std::vector<double> &f_before,
                             const std::vector<double> &f_before_scale,
                             const std::vector<std::size_t> &f_before_terms) {
    const int n = integ.size();
    const int nc = integ.columns();
    const HeldRoot &root = plan.roots[static_cast<std::size_t>(surface)];
    RootTauInfo out;
    out.surface = surface;
    out.reads_state = root.reads_state;
    out.grazing_near_miss = grazing_near_miss;
    for (const HeldRootSlot &sl : root.slots) {
        if (sl.in_rhs && sl.is_jump) {
            out.has_rhs_jump = true;
            break;
        }
    }
    host.eval_root_grad(surface, t, x, out.sp, out.gx, out.gt);
    std::vector<double> gp(static_cast<std::size_t>(nc), 0.0);
    host.eval_root_gp(surface, t, x, gp);
    if (static_cast<int>(gp.size()) < nc)
        gp.resize(static_cast<std::size_t>(nc), 0.0);

    out.tau.assign(static_cast<std::size_t>(nc), 0.0);

    // Near-miss grazing dip (e.g. `graze_exact` undershooting by 1e-15): any
    // column whose numerator has a nonzero term moves the graze.
    if (grazing_near_miss) {
        out.grazing = true;
        for (int j = 0; j < nc; ++j) {
            const double *sj = s_before.data() + static_cast<std::size_t>(j) * n;
            const crossing::Sum num =
                sparse_col_num(out.sp, out.gx, sj, gp[static_cast<std::size_t>(j)]);
            if (num.terms > 0 && !crossing::zero_to_within_rounding(num))
                out.tau[static_cast<std::size_t>(j)] = std::numeric_limits<double>::quiet_NaN();
        }
        return out;
    }

    const crossing::Sum gdot =
        sparse_gdot(out.sp, out.gx, out.gt, f_before, f_before_scale, f_before_terms);
    const bool exact_graze = !std::isfinite(gdot.value) || !std::isfinite(gdot.scale) ||
                             crossing::zero_to_within_rounding(gdot);
    bool near_graze = exact_graze;

    const double tol_g = host.root_tol_g(surface, t, x, out.sp, out.gx);
    if (!exact_graze && std::fabs(gdot.value) > 0.0) {
        out.sigma_t = tol_g / std::fabs(gdot.value);
        // #2055 comment 2 items 1 & 3: probe ġ along the old flow across ±δt
        // (one rest-band of location uncertainty) to catch both slightly
        // overshooting quadratic grazes (`graze_exact`) and cubic/higher-order
        // touches (`g ∝ (t - t*)³`) whose ġ vanishes inside the uncertainty
        // band, while staying invariant to linear/stiff transversal crossings.
        if (out.has_rhs_jump && tol_g > 0.0) {
            const double span_cap = (t_span > 0.0) ? (0.1 * t_span) : 0.1;
            const double dt_unc = std::min(held::kHeldRestBand * out.sigma_t, span_cap);
            if (dt_unc > 0.0) {
                auto probe_gdot = [&](double dir, double &val) -> bool {
                    const double tp = t + dir * dt_unc;
                    std::vector<double> xp(static_cast<std::size_t>(n));
                    for (int i = 0; i < n; ++i)
                        xp[static_cast<std::size_t>(i)] =
                            x[i] + dir * dt_unc * f_before[static_cast<std::size_t>(i)];
                    std::vector<double> fp(static_cast<std::size_t>(n), 0.0);
                    integ.flows(tp, xp.data(), fp.data());
                    if (!all_finite(fp))
                        return false;
                    std::vector<int> spp;
                    std::vector<double> gxp;
                    double gtp = 0.0;
                    host.eval_root_grad(surface, tp, xp.data(), spp, gxp, gtp);
                    double gd = gtp;
                    for (std::size_t k = 0; k < spp.size(); ++k)
                        gd += gxp[k] * fp[static_cast<std::size_t>(spp[k])];
                    if (!std::isfinite(gd))
                        return false;
                    val = gd;
                    return true;
                };
                double gd_p = 0.0, gd_m = 0.0;
                const bool ok_p = probe_gdot(+1.0, gd_p);
                const bool ok_m = probe_gdot(-1.0, gd_m);
                const double ag = std::fabs(gdot.value);
                if ((ok_p &&
                     (gd_p * gdot.value <= 0.0 || std::fabs(gd_p - gdot.value) >= 0.5 * ag)) ||
                    (ok_m &&
                     (gd_m * gdot.value <= 0.0 || std::fabs(gd_m - gdot.value) >= 0.5 * ag))) {
                    near_graze = true;
                }
            }
        }
    }

    out.grazing = near_graze;
    for (int j = 0; j < nc; ++j) {
        const double *sj = s_before.data() + static_cast<std::size_t>(j) * n;
        const crossing::Sum num =
            sparse_col_num(out.sp, out.gx, sj, gp[static_cast<std::size_t>(j)]);
        if (near_graze) {
            if (num.terms > 0)
                out.tau[static_cast<std::size_t>(j)] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        const double tv = -num.value / gdot.value;
        out.tau[static_cast<std::size_t>(j)] =
            std::isfinite(tv) ? tv : std::numeric_limits<double>::quiet_NaN();
    }
    return out;
}

// Saved record of a recently applied instant/root batch for D15 near-tie checks.
struct RecentBatch {
    bool valid = false;
    double t = 0.0;
    double band = 0.0;
    std::vector<HeldFlip> orig_flips;
    std::vector<HeldFlip> new_flips;
    std::vector<int> surfaces; // empty for scheduled instants
};

struct RecentEventBatch {
    bool valid = false;
    double t = 0.0;
    double band = 0.0;
    std::vector<double> x_before;
    std::vector<double> x_after;
    std::vector<double> tau; // length nc
    std::vector<crossing::Fire> fires;
};

// Adds to `flips` the switches that flipped just before `t`. What reads one may fire a double after
// it, where the switch is strict (`time > T`), or where a root search next looks. On the run's
// first double those are the ones on its start.
void add_flips_just_before(FlipsHere &flips, const RecentBatch &last, const HeldPlan &plan,
                           double t0, double t, double root_tol, int nc) {
    const double since = t - last.t;
    if (last.valid && since > 0.0 && (since <= root_tol || just_after(last.t) == t))
        for (std::size_t k = 0; k < last.new_flips.size(); ++k)
            flips.add(last.orig_flips[k], last.new_flips[k], speeds_of(last.new_flips[k], nc));
    if (just_after(t0) != t)
        return;
    for (const HeldFlip &was : plan.start_row_flips) {
        HeldFlip is = was;
        is.value = plan.branches[static_cast<std::size_t>(was.slot)];
        flips.add(was, is, speeds_of(is, nc));
    }
}

// How fast an event moves that came of what happened a double before it, where reading its trigger
// again does not tell of what: its clocks have not moved yet, or an event there moved a switch onto
// that time. It is the speed all of that has in a column, and NaN, which the run refuses, where
// they differ. An event there tells only that nothing moved, for what it moved may be elsewhere.
void speed_just_past(const FlipsHere &flips, const RecentEventBatch &events, double t,
                     std::vector<double> &speed) {
    const bool past_events = events.valid && just_after(events.t) == t;
    for (std::size_t j = 0; j < speed.size(); ++j) {
        if (!flips.speeds.empty())
            speed[j] = flips.speeds.front()[j];
        const bool apart =
            std::any_of(flips.speeds.begin(), flips.speeds.end(),
                        [&](const auto &other) { return !taus_agree(other[j], speed[j]); });
        if (apart || (past_events && events.tau[j] != 0.0))
            speed[j] = std::numeric_limits<double>::quiet_NaN();
    }
}

// How fast column `j` moves the switches of one instant whose crossings the run knows: those the
// plan schedules that the system reads, and the surfaces hit. `ambiguous` where they move apart.
double tau_of_crossings(const std::vector<HeldFlip> &scheduled,
                        const std::map<int, RootTauInfo> &hit_taus, int j, bool &ambiguous) {
    ambiguous = false;
    std::optional<double> common;
    const auto note = [&](double tau) {
        if (!common.has_value())
            common = tau;
        else if (!taus_agree(*common, tau))
            ambiguous = true;
    };
    for (const HeldFlip &fl : scheduled)
        if (fl.in_rhs)
            note(flip_rate_for_col(fl, j));
    for (const auto &[surf, rti] : hit_taus)
        if (!rti.grazing_near_miss)
            note(rti.tau[static_cast<std::size_t>(j)]);
    return common.value_or(0.0);
}

// Whether a rooted slot jumps the system, and does not bend it. `surface` is its own, or -1.
bool slot_jumps(const HeldPlan &plan, int surface, int slot) {
    for (std::size_t r = 0; r < plan.roots.size(); ++r) {
        if (surface >= 0 && static_cast<std::size_t>(surface) < plan.roots.size() &&
            r != static_cast<std::size_t>(surface))
            continue;
        for (const HeldRootSlot &sl : plan.roots[r].slots)
            if (sl.slot == slot)
                return sl.is_jump;
    }
    return true;
}

// The columns whose crossings are in a different order at a changed parameter,
// at surfaces another switch's flip moved (RootSettleInfo::moved_off,
// moved_onto): one hit whose own crossing moves apart from that flip's crosses
// alone for as long, and so does one the flip leaves on a boundary that moves
// apart from it (contract D12). `driving_tau(j, ambiguous)` is the flip's.
void check_moved_surfaces(Integrator &integ, Host &host, const HeldPlan &plan, double t,
                          double t_span, const double *x, const RootSettleInfo &info,
                          const std::map<int, RootTauInfo> &hit_taus,
                          const std::vector<double> &s_before, const std::vector<double> &f_before,
                          const std::vector<double> &f_before_scale,
                          const std::vector<std::size_t> &f_before_terms,
                          const std::function<double(int, bool &)> &driving_tau,
                          std::vector<int> &at_a_tie) {
    const auto tie = [&](int j) {
        if (std::find(at_a_tie.begin(), at_a_tie.end(), j) == at_a_tie.end())
            at_a_tie.push_back(j);
    };
    for (const int r : info.moved_off) {
        const auto hit = hit_taus.find(r);
        if (hit == hit_taus.end() || !hit->second.has_rhs_jump)
            continue;
        for (int j = 0; j < integ.columns(); ++j) {
            bool ambiguous = false;
            driving_tau(j, ambiguous);
            if (ambiguous)
                tie(j);
        }
    }
    for (const int r : info.moved_onto) {
        const RootTauInfo rti =
            compute_root_tau(integ, host, plan, r, /*grazing_near_miss=*/false, t, t_span, x,
                             s_before, f_before, f_before_scale, f_before_terms);
        if (!rti.has_rhs_jump)
            continue;
        for (int j = 0; j < integ.columns(); ++j) {
            const double tau = rti.tau[static_cast<std::size_t>(j)];
            bool ambiguous = false;
            const double driving = driving_tau(j, ambiguous);
            // The two are read where the run stands, a few roundings off the
            // boundary, so they agree to that and not to the bit.
            const double off = host.event_jump_rel_tol() * (std::fabs(tau) + std::fabs(driving));
            if (rti.grazing ? !std::isfinite(tau) : !(std::fabs(tau - driving) <= off))
                tie(j);
        }
    }
}

// Tests whether flipping two disjoint sets of flips (cur_orig/cur_new vs
// nbr_orig/nbr_new) commutes in f(t, x) and does not couple into each other's
// rooted surface normal speeds. Adds order-dependent columns to `at_a_tie`.
void check_d15_pair(Integrator &integ, Host &host, const HeldPlan &plan, double t, const double *x,
                    const std::vector<HeldFlip> &cur_orig, const std::vector<HeldFlip> &cur_new,
                    const std::vector<int> &cur_surfaces, const std::vector<HeldFlip> &nbr_orig,
                    const std::vector<HeldFlip> &nbr_new, const std::vector<int> &nbr_surfaces,
                    std::vector<int> &at_a_tie) {
    const int n = integ.size();
    const int nc = integ.columns();
    if (cur_new.empty() || nbr_new.empty() || nc == 0)
        return;
    // Skip if two groups touch overlapping slots (same switch crossing again).
    std::unordered_set<int> cur_slots;
    bool cur_has_rhs = false;
    for (const HeldFlip &fl : cur_new) {
        cur_slots.insert(fl.slot);
        if (fl.in_rhs)
            cur_has_rhs = true;
    }
    bool nbr_has_rhs = false;
    for (const HeldFlip &fl : nbr_new) {
        if (cur_slots.count(fl.slot))
            return;
        if (fl.in_rhs)
            nbr_has_rhs = true;
    }
    if (!cur_has_rhs || !nbr_has_rhs)
        return;

    // Check if any column separates ANY in-RHS flip in `cur_new` from ANY
    // in-RHS flip in `nbr_new` (handling multi-flip stops and bends alike).
    std::vector<int> sep_cols;
    for (int j = 0; j < nc; ++j) {
        bool separates = false;
        for (const HeldFlip &fa : cur_new) {
            if (!fa.in_rhs)
                continue;
            const double tc = flip_rate_for_col(fa, j);
            for (const HeldFlip &fb : nbr_new) {
                if (!fb.in_rhs)
                    continue;
                const double tn = flip_rate_for_col(fb, j);
                if (!taus_agree(tc, tn)) {
                    separates = true;
                    break;
                }
            }
            if (separates)
                break;
        }
        if (separates)
            sep_cols.push_back(j);
    }
    if (sep_cols.empty())
        return;

    // Snapshot active branches of all probed slots before the 4-corner probe so
    // restoration is exact even if an intervening flip touched a neighbor slot.
    std::vector<HeldFlip> snap_nbr;
    snap_nbr.reserve(nbr_new.size());
    for (const HeldFlip &fl : nbr_new) {
        HeldFlip sf = fl;
        sf.value = host.branch(fl.slot);
        snap_nbr.push_back(std::move(sf));
    }
    std::vector<HeldFlip> snap_cur;
    snap_cur.reserve(cur_new.size());
    for (const HeldFlip &fl : cur_new) {
        HeldFlip sf = fl;
        sf.value = host.branch(fl.slot);
        snap_cur.push_back(std::move(sf));
    }

    // Evaluate all 4 corners (00, 10, 01, 11) of (cur, nbr) at (t, x), then
    // restore the exact snapshot (restoring cur last so host's recent-flip
    // witness stays on cur).
    auto eval_corner = [&](const std::vector<HeldFlip> &a, const std::vector<HeldFlip> &b,
                           std::vector<double> &fout) {
        host.flip(a);
        host.flip(b);
        bool dep_rhs = false;
        host.update_dependents(t, x, dep_rhs);
        integ.parameters_changed();
        fout.assign(static_cast<std::size_t>(n), 0.0);
        integ.flows(t, x, fout.data());
    };
    std::vector<double> f00, f10, f01, f11;
    eval_corner(cur_orig, nbr_orig, f00);
    eval_corner(cur_new, nbr_orig, f10);
    eval_corner(cur_orig, nbr_new, f01);
    eval_corner(cur_new, nbr_new, f11);
    host.flip(snap_nbr);
    host.flip(snap_cur);
    bool dep_rhs = false;
    host.update_dependents(t, x, dep_rhs);
    integ.parameters_changed();

    // 1. Check direct coupling: does flipping nbr change gdot of cur_surfaces,
    //    or does flipping cur change gdot of nbr_surfaces?
    auto flow_changes_surface = [&](const std::vector<int> &surfs, const std::vector<double> &fa,
                                    const std::vector<double> &fb) -> bool {
        for (int r : surfs) {
            if (r < 0 || static_cast<std::size_t>(r) >= plan.roots.size())
                continue;
            std::vector<int> sp;
            std::vector<double> gx;
            double gt = 0.0;
            host.eval_root_grad(r, t, x, sp, gx, gt);
            crossing::Sum diff;
            for (std::size_t k = 0; k < sp.size(); ++k) {
                const auto si = static_cast<std::size_t>(sp[k]);
                const double ta = gx[k] * fa[si];
                const double tb = gx[k] * fb[si];
                diff.value += tb - ta;
                diff.scale += std::fabs(ta) + std::fabs(tb);
                if (ta != 0.0)
                    ++diff.terms;
                if (tb != 0.0)
                    ++diff.terms;
            }
            if (!crossing::zero_to_within_rounding(diff))
                return true;
        }
        return false;
    };

    const bool coupled = flow_changes_surface(cur_surfaces, f00, f01) ||
                         flow_changes_surface(nbr_surfaces, f00, f10);

    // 2. Check non-commutativity in f: (f00 - f10 - f01 + f11) != 0.
    bool non_commuting = coupled;
    if (!non_commuting) {
        for (int i = 0; i < n; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            if (!std::isfinite(f00[ui]) || !std::isfinite(f10[ui]) || !std::isfinite(f01[ui]) ||
                !std::isfinite(f11[ui])) {
                non_commuting = true;
                break;
            }
            crossing::Sum c;
            c.value = (f00[ui] - f10[ui]) - (f01[ui] - f11[ui]);
            c.scale =
                std::fabs(f00[ui]) + std::fabs(f10[ui]) + std::fabs(f01[ui]) + std::fabs(f11[ui]);
            c.terms = (f00[ui] != 0.0 ? 1 : 0) + (f10[ui] != 0.0 ? 1 : 0) +
                      (f01[ui] != 0.0 ? 1 : 0) + (f11[ui] != 0.0 ? 1 : 0);
            if (!crossing::zero_to_within_rounding(c)) {
                non_commuting = true;
                break;
            }
        }
    }
    if (non_commuting) {
        for (int j : sep_cols) {
            if (std::find(at_a_tie.begin(), at_a_tie.end(), j) == at_a_tie.end())
                at_a_tie.push_back(j);
        }
    }
}

// Tells the host the events that read the state and are not to be read as turned at `t`, on the
// branches set: `turns` leaves such a trigger as it was, and what it reads between two of them is
// the rounding of when they turn. `sin(2*pi*time/24) > 0` and `time % 24 < 12` both turn at 12, and
// a trigger on one without the other does not fire there. One that is the same whichever side the
// rounded switches are on (`time == 12`) is read as it is.
void hold_between_turns(Integrator &integ, Host &host, const HeldPlan &plan, const Turns &turns,
                        double t) {
    const std::vector<Turn> turned = turns.in_rounding();
    std::vector<signed char> sides;
    if (!turned.empty()) {
        std::vector<HeldFlip> back;
        for (const Turn &turn : turned)
            back.push_back(HeldFlip{turn.slot, host.branch(turn.slot), false, {}, {}});
        for (const HeldDependent &dep : plan.dependents)
            back.push_back(HeldFlip{dep.slot, host.branch(dep.slot), dep.in_rhs, {}, {}});
        const auto read = [&](bool all, double Turn::*side, double at) {
            std::vector<HeldFlip> set;
            for (const Turn &turn : turned)
                if (all || turns.rounded(turn))
                    set.push_back(HeldFlip{turn.slot, turn.*side, false, {}, {}});
            host.row_branches(back);
            host.row_branches(set);
            bool rhs = false;
            for (std::size_t pass = 0; pass <= plan.dependents.size(); ++pass)
                if (!host.update_dependents(at, integ.state(), rhs))
                    break;
            return host.read_triggers(at, integ.state());
        };
        const std::vector<char> past =
            read(true, &Turn::after, just_after(std::max(t, turns.last())));
        const std::vector<char> after = read(false, &Turn::after, t);
        const std::vector<char> before = read(false, &Turn::before, t);
        host.row_branches(back);
        integ.parameters_changed();
        for (std::size_t ei = 0; ei < past.size(); ++ei)
            sides.push_back(past[ei] == after[ei] || past[ei] == before[ei] ? past[ei] : -1);
    }
    host.hold_triggers(std::move(sides));
}

// Whether a switch holds another value at the start `t0` than past it. Then it tells the host the
// events that read the state and are not to be read as turned at `t0`: one that reads just past it,
// on the branches set, as the run this one goes on from left it. That run ended on the switch and
// has taken its turn (`cos(2*pi*time/12) > -0.5` turns on at 8, and is false at 8 by rounding).
bool hold_as_past_the_start(Integrator &integ, Host &host, const HeldPlan &plan, double t0) {
    if (plan.start_row_flips.empty())
        return false;
    const std::vector<char> past = host.read_triggers(just_after(t0), integ.state());
    host.hold_triggers({past.begin(), past.end()});
    return true;
}

// Leaves out of `flips` those of the slots of `moved`.
void drop_slots(std::vector<HeldFlip> &flips, const std::vector<HeldFlip> &moved) {
    flips.erase(std::remove_if(flips.begin(), flips.end(),
                               [&](const HeldFlip &fl) { return sets(moved, fl.slot); }),
                flips.end());
}

} // namespace

void run(Integrator &integ, Host &host, const HeldPlan &plan, const std::vector<double> &t_out) {
    if (t_out.empty())
        return;
    const double t0 = t_out.front();
    const double t_last = t_out.back();
    const double t_span = (t_last > t0) ? (t_last - t0) : 1.0;
    StopSchedule sched(plan, t0);
    const int n = integ.size();
    // What a row reads at the instant the run last took (HeldInstant::row_flips),
    // and where: at the start, the plan's start_row_flips.
    std::vector<HeldFlip> row_flips = plan.start_row_flips;
    double row_flips_t = t0;
    // Where the run last flipped a switch the plan schedules, a jump's or a bend's, and where its
    // events are read once more (below).
    double flips_t = plan.start_row_flips.empty() ? -never_again : t0;
    double read_again_at = never_again;
    auto took = [&](const HeldInstant *in) {
        if (in == nullptr)
            return;
        row_flips = in->row_flips;
        row_flips_t = in->t;
        if (!in->flips.empty())
            flips_t = in->t;
        sched.took(*in, host);
    };
    // A replan at t sets the slots an event moved: a row at t reads them as
    // their conditions give them there with what the event wrote
    // (rr.row_flips), else where they are now.
    auto replanned = [&](double t, const HeldRescheduleResult &rr) {
        if (row_flips_t != t) {
            row_flips.clear();
            row_flips_t = t;
        }
        flips_t = t;
        sched.moved(rr.immediate_flips);
        drop_slots(row_flips, rr.immediate_flips);
        row_flips.insert(row_flips.end(), rr.row_flips.begin(), rr.row_flips.end());
    };
    // A row on such an instant reads the slots of row_flips, and the switches
    // that read them as they read them there: each dependent slot, and each
    // rooted slot by its condition at the row's state (`max(dose, X)` beside
    // `dose`'s `time <= 2` at 2), as at an instant (G7 step 2) but as written,
    // as today's engine reads a row. A row at the start or at an instant with
    // no row_flips reads its rooted slots so too: one on its own surface there
    // was set to the side past it (G9), where its condition gives the side
    // before (`floor(15*X)` at X = 1 falling). All are set back after the row.
    std::vector<HeldFlip> row_back;
    std::vector<HeldFlip> row_rooted;
    std::vector<double> row_u;
    const int n_rooted = host.n_roots();
    auto rooted_at = [&](double t, const double *x) {
        row_rooted.clear();
        host.eval_roots(t, x, row_u);
        for (int r = 0; r < n_rooted; ++r) {
            const HeldRoot &root = plan.roots[static_cast<std::size_t>(r)];
            const double u = row_u[static_cast<std::size_t>(r)];
            for (std::size_t j = 0; j < root.slots.size(); ++j) {
                const HeldRootSlot &sl = root.slots[j];
                const double scale = host.eval_roundn_scale(r, static_cast<int>(j), t, x);
                const double want = slot_value_at(sl, u, scale);
                const double cur = host.branch(sl.slot);
                if (!(want == cur || (std::isnan(want) && std::isnan(cur))))
                    row_rooted.push_back(HeldFlip{sl.slot, want, sl.in_rhs, {}, {}});
            }
        }
    };
    // Sets the slots as a row at `t` reads them, keeping in row_back what
    // they held: false, with nothing set, where it reads them as they are.
    auto read_as_written = [&](double t, const double *x) -> bool {
        const bool flips = row_flips_t == t && !row_flips.empty();
        if (!flips) {
            if (row_flips_t == t && n_rooted > 0)
                rooted_at(t, x);
            if (row_flips_t != t || n_rooted == 0 || row_rooted.empty())
                return false;
        }
        row_back.clear();
        for (const HeldFlip &fl : row_flips)
            row_back.push_back(HeldFlip{fl.slot, host.branch(fl.slot), fl.in_rhs, {}, {}});
        for (const HeldDependent &dep : plan.dependents)
            row_back.push_back(HeldFlip{dep.slot, host.branch(dep.slot), dep.in_rhs, {}, {}});
        for (int r = 0; r < n_rooted; ++r)
            for (const HeldRootSlot &sl : plan.roots[static_cast<std::size_t>(r)].slots)
                row_back.push_back(HeldFlip{sl.slot, host.branch(sl.slot), sl.in_rhs, {}, {}});
        if (flips)
            host.row_branches(row_flips);
        else
            host.row_branches(row_rooted);
        const std::size_t passes = plan.dependents.size() + static_cast<std::size_t>(n_rooted) + 1;
        for (std::size_t pass = 0; pass < passes; ++pass) {
            bool dep_rhs = false;
            bool changed = host.update_dependents(t, x, dep_rhs);
            rooted_at(t, x);
            if (!row_rooted.empty()) {
                host.row_branches(row_rooted);
                changed = true;
            }
            if (!changed)
                break;
        }
        integ.parameters_changed();
        return true;
    };
    auto put_back = [&]() {
        host.row_branches(row_back);
        integ.parameters_changed();
    };
    auto row = [&](int i, double t) {
        const double *x = integ.state();
        const bool read = read_as_written(t, x);
        host.row(i, t, x, integ.sensitivities());
        if (read)
            put_back();
    };
    // The events of an instant read each switch as a row there reads it
    // (#2388): SBML reads an event at the time it fires, where `time > 2`
    // at 2 is false though the run has taken the side past it (G7 step 2).
    // What runs after each fire (G7 step 4) sees the slots as the run holds
    // them, and the run goes on from those. Where that is not how the run holds
    // them, they are read once more a double later, past the crossing: a
    // trigger such a switch turns true fires there (D17). So does one that is on
    // its threshold at a bend and leaves it there, as `max(0, time - 2) > 0` does.
    auto next_event_time = [&]() {
        return host.n_events() > 0 ? std::min(host.next_pending_event_time(), read_again_at)
                                   : never_again;
    };
    auto fire_as_written = [&](double t, const std::vector<HeldEventStop> &stops,
                               const std::vector<RootHit> &hits, const std::vector<int> &seeds,
                               double root_tol, bool on_crossing,
                               const std::function<void(int)> &after_fire, std::vector<int> &fired,
                               std::vector<HeldEventFireInfo> *records = nullptr) -> bool {
        bool read = read_as_written(t, integ.state());
        hold_between_turns(integ, host, plan, sched.turns(t, host), t);
        bool read_any = read;
        const std::function<void(int)> hook = [&](int ei) {
            if (read)
                put_back();
            if (after_fire)
                after_fire(ei);
            read = read_as_written(t, integ.state());
            hold_between_turns(integ, host, plan, sched.turns(t, host), t);
            read_any = read_any || read;
        };
        const bool any = host.fire_events(t, integ.state(), sched.event_stops(stops, t, host), hits,
                                          seeds, root_tol, on_crossing, hook, fired, records);
        if (read)
            put_back();
        read_again_at = read_any || flips_t == t ? just_after(t) : never_again;
        return any;
    };
    const int nc = integ.columns();
    const bool has_roots = host.n_roots() > 0;
    const bool has_events = host.n_events() > 0;
    for (const HeldInstant &in : plan.instants)
        check_clocks(in, n);
    std::vector<double> f(static_cast<std::size_t>(n));
    std::vector<double> fs(static_cast<std::size_t>(n) * static_cast<std::size_t>(nc));

    // The right-hand side on branches just set, the columns' with it where
    // the integrator gives theirs, checked before the integrator is handed
    // them (D8).
    auto check_flows = [&](double t, const double *s, const std::vector<double> *lim = nullptr) {
        if (lim != nullptr) {
            host.require_finite(t, integ.state(), lim->data(), nullptr);
            return;
        }
        const bool cols = integ.flows(t, integ.state(), f.data(), nc > 0 ? s : nullptr,
                                      nc > 0 ? fs.data() : nullptr) &&
                          nc > 0;
        if (cols && !all_finite(fs))
            columns_inside(integ, host, t, integ.state(), f, s, fs);
        host.require_finite(t, integ.state(), f.data(), cols ? fs.data() : nullptr);
    };

    // At the start of a rooted run, classify any state/root_on_t switch on its
    // surface by G9 (contract G9, D13, D16) and sync root cells before stepping.
    std::vector<double> start_lim;
    bool has_start_lim = false;
    // A slot that reads others takes the value they give it past the start,
    // where one of them may leave a surface (`floor(ceil(t))` at 0).
    bool start_dep_rhs = false;
    if (host.update_dependents(t0, integ.state(), start_dep_rhs)) {
        integ.parameters_changed();
        if (start_dep_rhs && !has_roots)
            integ.restart(t0, integ.state(), nc > 0 ? integ.sensitivities() : nullptr);
    }
    if (has_roots) {
        bool rhs_ch = false;
        bool root_ch = false;
        RootSettleInfo start_info;
        settle_roots(integ, host, plan, t0, integ.state(), {}, rhs_ch, root_ch, start_lim,
                     has_start_lim, /*allow_second_order_cascade=*/false,
                     nc > 0 ? &start_info : nullptr);
        // Contract G9 & D13: for a jumping surface starting on g == 0, refuse
        // columns that move the state off the surface (g_p + g_x·s != 0) or
        // that move gdot off 0 on a parked kind border (a = 0 / b = 0).
        if (nc > 0) {
            const double *s0 = integ.sensitivities();
            std::vector<int> start_no_tau;
            auto add_no_tau = [&](int j) {
                if (std::find(start_no_tau.begin(), start_no_tau.end(), j) == start_no_tau.end())
                    start_no_tau.push_back(j);
            };
            for (const SettledSurface &ss : start_info.surfaces) {
                if (!ss.exact_on || !ss.has_rhs_jump || !ss.flow_jumps_on_surface)
                    continue;
                std::vector<double> gp(static_cast<std::size_t>(nc), 0.0);
                host.eval_root_gp(ss.surface, t0, integ.state(), gp);
                if (static_cast<int>(gp.size()) < nc)
                    gp.resize(static_cast<std::size_t>(nc), 0.0);
                for (int j = 0; j < nc; ++j) {
                    const double *sj = s0 + static_cast<std::size_t>(j) * n;
                    const crossing::Sum num =
                        sparse_col_num(ss.sp, ss.gx, sj, gp[static_cast<std::size_t>(j)]);
                    if (num.terms > 0 && !crossing::zero_to_within_rounding(num))
                        add_no_tau(j);
                }
                if (ss.parked) {
                    std::vector<int> border_cols;
                    host.eval_gdot_column_moves(ss.surface, t0, integ.state(), s0, ss.sp, ss.gx,
                                                ss.gt, border_cols);
                    for (int j : border_cols)
                        add_no_tau(j);
                }
            }
            if (!start_no_tau.empty())
                host.refuse_columns(t0, {}, start_no_tau);
        }
        if (has_start_lim)
            integ.set_restart_limit(t0, integ.state(), start_lim.data());
        if (rhs_ch || root_ch || start_dep_rhs)
            integ.restart(t0, integ.state(), nc > 0 ? integ.sensitivities() : nullptr);
        if (has_start_lim)
            integ.set_restart_limit(t0, integ.state(), start_lim.data());
    }

    // Events at t0 (issue #2056): initialize baselines from EventCarry /
    // initialValue, fire any t0 batch with G7 step 4 re-reads, step 6 column
    // jump (τ = 0), and step 7 rescheduling, then finalize start_hold /
    // flat_start and sync event roots.
    if (has_events) {
        std::vector<int> t0_firing;
        bool t0_ev_fired = false;
        std::vector<double> t0_s_after;
        // Each trigger is read as written at the start too, and once more past it.
        const auto read_at_start = [&](const std::function<bool()> &read) {
            const bool set =
                hold_as_past_the_start(integ, host, plan, t0) && read_as_written(t0, integ.state());
            const bool any = read();
            if (set)
                put_back();
            read_again_at = flips_t == t0 ? just_after(t0) : read_again_at;
            return any;
        };
        if (read_at_start(
                [&] { return host.init_events_at_start(t0, integ.state(), t0_firing); })) {
            std::vector<double> t0_x_before(integ.state(), integ.state() + n);
            std::vector<double> t0_s_before;
            if (nc > 0) {
                t0_s_before.assign(integ.sensitivities(),
                                   integ.sensitivities() +
                                       static_cast<std::size_t>(n) * static_cast<std::size_t>(nc));
            }
            std::vector<int> moved_events;
            std::vector<SettledSurface> t0_ev_settled;
            auto on_after_fire_t0 = [&](int fired_ei) {
                if (host.event_moves_schedule(fired_ei)) {
                    moved_events.push_back(fired_ei);
                    HeldRescheduleResult rr = host.reschedule(t0, t_last, integ.state(), nullptr,
                                                              {fired_ei}, /*with_future=*/false);
                    if (!rr.immediate_flips.empty()) {
                        host.flip(rr.immediate_flips);
                        replanned(t0, rr);
                        bool dep_rhs = false;
                        host.update_dependents(t0, integ.state(), dep_rhs);
                        integ.parameters_changed();
                    }
                }
                if (has_roots) {
                    host.note_event_on_surface(t0, integ.state(), fired_ei);
                    bool rrhs = false;
                    bool rch = false;
                    std::vector<double> rlim;
                    bool has_rlim = false;
                    RootSettleInfo ev_si;
                    settle_roots(integ, host, plan, t0, integ.state(), {}, rrhs, rch, rlim,
                                 has_rlim, /*allow_second_order_cascade=*/true,
                                 nc > 0 ? &ev_si : nullptr);
                    if (nc > 0) {
                        for (auto &ss : ev_si.surfaces)
                            t0_ev_settled.push_back(std::move(ss));
                    }
                    if (has_rlim) {
                        start_lim = std::move(rlim);
                        has_start_lim = true;
                    }
                }
            };
            std::vector<int> fired;
            std::vector<HeldEventFireInfo> t0_records;
            t0_ev_fired = fire_as_written(t0, {}, {}, t0_firing, 0.0,
                                          /*on_crossing=*/false, on_after_fire_t0, fired,
                                          nc > 0 ? &t0_records : nullptr);
            if (nc > 0 && t0_ev_fired && !t0_records.empty()) {
                std::vector<char> assigned_before(static_cast<std::size_t>(n), 0);
                std::vector<char> species_moves(static_cast<std::size_t>(n), 0);
                for (int si = 0; si < n; ++si) {
                    for (int j = 0; j < nc; ++j) {
                        if (t0_s_before[static_cast<std::size_t>(j) * static_cast<std::size_t>(n) +
                                        static_cast<std::size_t>(si)] != 0.0) {
                            species_moves[static_cast<std::size_t>(si)] = 1;
                            break;
                        }
                    }
                }
                crossing::Batch batch;
                batch.n = static_cast<std::size_t>(n);
                batch.np = static_cast<std::size_t>(nc);
                batch.s_before = t0_s_before;
                batch.f_before.assign(static_cast<std::size_t>(n), 0.0);
                batch.f_after.assign(static_cast<std::size_t>(n), 0.0);
                batch.tau.assign(static_cast<std::size_t>(nc), 0.0);
                batch.fires.resize(t0_records.size());
                for (std::size_t fi = 0; fi < t0_records.size(); ++fi) {
                    host.build_event_fire_jacobian(t0, t0_records[fi], t0_x_before, assigned_before,
                                                   species_moves, /*any_tau_moves=*/false,
                                                   batch.fires[fi]);
                    batch.fires[fi].place = fi;
                    for (std::size_t row : batch.fires[fi].rows) {
                        assigned_before[row] = 1;
                        species_moves[row] = 1;
                    }
                }
                t0_s_after = crossing::batch_jump(batch);
                // G9 surface-landing check after t0 event.
                std::vector<int> t0_no_tau;
                auto add_t0_no = [&](int j) {
                    if (std::find(t0_no_tau.begin(), t0_no_tau.end(), j) == t0_no_tau.end())
                        t0_no_tau.push_back(j);
                };
                for (const SettledSurface &ss : t0_ev_settled) {
                    if (!ss.exact_on || !ss.has_rhs_jump || !ss.flow_jumps_on_surface)
                        continue;
                    std::vector<double> gp(static_cast<std::size_t>(nc), 0.0);
                    host.eval_root_gp(ss.surface, t0, integ.state(), gp);
                    if (static_cast<int>(gp.size()) < nc)
                        gp.resize(static_cast<std::size_t>(nc), 0.0);
                    for (int j = 0; j < nc; ++j) {
                        const double *sj = t0_s_after.data() + static_cast<std::size_t>(j) * n;
                        const crossing::Sum num =
                            sparse_col_num(ss.sp, ss.gx, sj, gp[static_cast<std::size_t>(j)]);
                        if (num.terms > 0 && !crossing::zero_to_within_rounding(num))
                            add_t0_no(j);
                    }
                    if (ss.parked) {
                        std::vector<int> border_cols;
                        host.eval_gdot_column_moves(ss.surface, t0, integ.state(),
                                                    t0_s_after.data(), ss.sp, ss.gx, ss.gt,
                                                    border_cols);
                        for (int j : border_cols)
                            add_t0_no(j);
                    }
                }
                if (!t0_no_tau.empty())
                    host.refuse_columns(t0, {}, t0_no_tau);
            }
            if (!moved_events.empty()) {
                const double *s_for_resched =
                    nc > 0 ? (t0_s_after.empty() ? integ.sensitivities() : t0_s_after.data())
                           : nullptr;
                HeldRescheduleResult rr = host.reschedule(t0, t_last, integ.state(), s_for_resched,
                                                          moved_events, /*with_future=*/true);
                if (!rr.immediate_flips.empty()) {
                    host.flip(rr.immediate_flips);
                    replanned(t0, rr);
                    bool dep_rhs = false;
                    host.update_dependents(t0, integ.state(), dep_rhs);
                    integ.parameters_changed();
                }
                for (const HeldInstant &in : rr.instants)
                    check_clocks(in, n);
                sched.replace_after(t0, std::move(rr), moved_events, plan, host);
            }
        }
        const auto finish = [&] {
            host.finish_events_at_start(t0, integ.state(), t0_ev_fired);
            return t0_ev_fired;
        };
        t0_ev_fired ? read_at_start(finish) : finish();
        if (t0_ev_fired) {
            if (has_start_lim)
                integ.set_restart_limit(t0, integ.state(), start_lim.data());
            const double *s_reinit =
                nc > 0 ? (t0_s_after.empty() ? integ.sensitivities() : t0_s_after.data()) : nullptr;
            integ.restart(t0, integ.state(), s_reinit);
            if (has_start_lim)
                integ.set_restart_limit(t0, integ.state(), start_lim.data());
        }
    }

    // The branches the run starts on are the side after the start (D1 (a));
    // a model with none is today's, whose start the solver reads first.
    if (!plan.branches.empty())
        check_flows(t0, integ.sensitivities(), has_start_lim ? &start_lim : nullptr);
    if (has_roots)
        host.check_rest(t0, t0, t_last, integ.state(), false);
    row(0, t0);

    const int n_out = static_cast<int>(t_out.size());
    double t_prev_row = t0;
    RecentBatch last_sched;
    // All scheduled flips at the last scheduled stop (including non-RHS flips),
    // checked against a strict event fire moved 1 ulp past that crossing (#2376).
    RecentBatch last_sched_any;
    RecentBatch last_root;
    RecentEventBatch last_event;

    // Unified G7 steps 1-7 sensitivity batch for models with events (issue #2056 Part 2).
    auto apply_event_columns_batch = [&](double t_evt, const Stop *sched_stop,
                                         const std::vector<RootHit> &all_hits, double root_tol,
                                         const Stop *next_sched_stop) {
        const bool steps_on = t_evt < t_last;
        const bool has_sched_flips = sched_stop != nullptr && sched_stop->instant != nullptr &&
                                     !sched_stop->instant->flips.empty();
        bool restart = (sched_stop != nullptr && sched_stop->pulse);

        std::vector<RootHit> switch_hits;
        std::vector<RootHit> event_hits;
        for (const RootHit &h : all_hits) {
            if (h.surface >= 0)
                switch_hits.push_back(h);
            if (h.event_idx >= 0)
                event_hits.push_back(h);
        }

        // 1. Capture pre-batch state: x⁻, s⁻, f⁻ (with scale/terms).
        const std::vector<double> x_before(integ.state(), integ.state() + n);
        const std::vector<double> s_before(
            integ.sensitivities(),
            integ.sensitivities() + static_cast<std::size_t>(n) * static_cast<std::size_t>(nc));
        std::vector<double> f_before(static_cast<std::size_t>(n), 0.0);
        std::vector<double> f_before_scale(static_cast<std::size_t>(n), 0.0);
        std::vector<std::size_t> f_before_terms(static_cast<std::size_t>(n), 0);
        integ.flows_with_scale(t_evt, x_before.data(), f_before.data(), f_before_scale.data(),
                               f_before_terms.data());

        if (has_sched_flips)
            host.check_departing_instant_refusals(t_evt, x_before.data(), *sched_stop->instant);
        std::vector<double> u_arrived;
        if (has_roots && has_sched_flips)
            host.eval_roots(t_evt, x_before.data(), u_arrived);
        if (!switch_hits.empty())
            host.check_departing_refusals(t_evt, x_before.data(), switch_hits);

        std::vector<int> extra_no_tau;
        std::vector<int> extra_at_a_tie;
        auto add_unique = [](std::vector<int> &v, int j) {
            if (std::find(v.begin(), v.end(), j) == v.end())
                v.push_back(j);
        };

        // Compute τ for switch root hits (before any flip or event write).
        std::map<int, RootTauInfo> hit_taus;
        double max_sw_sigma_t = 0.0;
        bool has_real_sw_hit = false;
        for (const RootHit &h : switch_hits) {
            if (h.surface < 0 || h.surface >= host.n_roots())
                continue;
            if (hit_taus.find(h.surface) != hit_taus.end())
                continue;
            RootTauInfo rti = compute_root_tau(integ, host, plan, h.surface, h.grazing_near_miss,
                                               t_evt, t_span, x_before.data(), s_before, f_before,
                                               f_before_scale, f_before_terms);
            if (!h.grazing_near_miss) {
                has_real_sw_hit = true;
                if (rti.reads_state && rti.sigma_t > max_sw_sigma_t)
                    max_sw_sigma_t = rti.sigma_t;
            }
            if (rti.has_rhs_jump && rti.grazing) {
                for (int j = 0; j < nc; ++j) {
                    if (!std::isfinite(rti.tau[static_cast<std::size_t>(j)]))
                        add_unique(extra_no_tau, j);
                }
            }
            hit_taus.emplace(h.surface, std::move(rti));
        }

        // Compute τ for located event root hits (before any flip or event write).
        std::map<int, HeldEventRootTau> ev_root_taus;
        double max_ev_sigma_t = 0.0;
        for (const RootHit &h : event_hits) {
            if (h.event_idx < 0 || ev_root_taus.find(h.event_idx) != ev_root_taus.end())
                continue;
            HeldEventRootTau ert =
                host.eval_event_root_tau(h.event_idx, t_evt, t_span, x_before.data(),
                                         s_before.data(), f_before, f_before_scale, f_before_terms);
            if (ert.reads_state && ert.sigma_t > max_ev_sigma_t)
                max_ev_sigma_t = ert.sigma_t;
            ev_root_taus.emplace(h.event_idx, std::move(ert));
        }

        if (!has_sched_flips && has_real_sw_hit)
            host.check_rest(t_evt, t_prev_row, t_last, x_before.data(), true);

        // 2. G7 step 2: scheduled switch flips + switch root settling.
        std::vector<HeldFlip> sched_orig;
        std::vector<HeldFlip> sched_new;
        bool sched_rhs = false;
        if (has_sched_flips) {
            for (const HeldFlip &fl : sched_stop->instant->flips) {
                HeldFlip of = fl;
                of.value = host.branch(fl.slot);
                sched_orig.push_back(std::move(of));
                sched_new.push_back(fl);
                if (fl.in_rhs)
                    sched_rhs = true;
            }
            host.flip(sched_stop->instant->flips);
            bool dep_rhs = false;
            if (host.update_dependents(t_evt, integ.state(), dep_rhs))
                sched_rhs = sched_rhs || dep_rhs;
            integ.parameters_changed();
        }

        bool root_rhs = false;
        bool root_ch = false;
        std::vector<double> lim;
        bool has_lim = false;
        RootSettleInfo settle_info;
        if (has_roots && (!switch_hits.empty() || has_sched_flips)) {
            settle_roots(integ, host, plan, t_evt, integ.state(), switch_hits, root_rhs, root_ch,
                         lim, has_lim, /*allow_second_order_cascade=*/true, &settle_info,
                         u_arrived.empty() ? nullptr : &u_arrived);
        }
        // Coupled-SCC ties on step-2 switch crossings.
        for (const SettledSurface &ss : settle_info.surfaces) {
            if (!ss.was_coupled || ss.scc_surfaces.empty())
                continue;
            auto it_a = hit_taus.find(ss.surface);
            if (it_a == hit_taus.end())
                continue;
            for (int peer : ss.scc_surfaces) {
                if (peer <= ss.surface)
                    continue;
                auto it_b = hit_taus.find(peer);
                if (it_b == hit_taus.end())
                    continue;
                if (!it_a->second.has_rhs_jump && !it_b->second.has_rhs_jump)
                    continue;
                for (int j = 0; j < nc; ++j) {
                    const double ta = it_a->second.tau[static_cast<std::size_t>(j)];
                    const double tb = it_b->second.tau[static_cast<std::size_t>(j)];
                    if (!std::isfinite(ta) || !std::isfinite(tb))
                        add_unique(extra_no_tau, j);
                    else if (!taus_agree(ta, tb))
                        add_unique(extra_at_a_tie, j);
                }
            }
        }

        // Build step-2 switch flip list with τ vectors (scheduled + rooted).
        const auto driving_sw_tau = [&](int j, bool &ambiguous) {
            return tau_of_crossings(sched_new, hit_taus, j, ambiguous);
        };
        check_moved_surfaces(integ, host, plan, t_evt, t_span, x_before.data(), settle_info,
                             hit_taus, s_before, f_before, f_before_scale, f_before_terms,
                             driving_sw_tau, extra_at_a_tie);
        std::map<int, const SettledSurface *> settled_by_surf;
        for (const SettledSurface &ss : settle_info.surfaces)
            settled_by_surf[ss.surface] = &ss;

        std::vector<HeldFlip> sw_orig_all;
        std::vector<HeldFlip> sw_new_all;
        FlipsHere crossed;                 // those of them that the instant is a crossing of
        std::vector<std::size_t> followed; // those that follow one, and only events read
        std::vector<HeldFlip> root_orig_flips;
        std::vector<HeldFlip> root_new_flips;
        std::vector<int> root_hit_surfaces;
        for (const auto &[surf, rti] : hit_taus) {
            if (!rti.grazing_near_miss)
                root_hit_surfaces.push_back(surf);
        }
        if (has_sched_flips) {
            for (std::size_t idx = 0; idx < sched_new.size(); ++idx) {
                sw_orig_all.push_back(sched_orig[idx]);
                sw_new_all.push_back(sched_new[idx]);
                crossed.add(sched_orig[idx], sched_new[idx], speeds_of(sched_new[idx], nc));
            }
        }
        for (std::size_t idx = 0; idx < settle_info.changed_flips.size(); ++idx) {
            HeldFlip fl = settle_info.changed_flips[idx];
            const double ov = settle_info.changed_old[idx];
            const int surf = settle_info.changed_surface[idx];
            const bool is_jump_slot = slot_jumps(plan, surf, fl.slot);
            const auto s_it = settled_by_surf.find(surf);
            const bool is_cascade =
                (surf < 0) ||
                (s_it != settled_by_surf.end() && s_it->second->from_parked_cascade) ||
                (hit_taus.find(surf) == hit_taus.end());
            std::vector<double> flip_tau(static_cast<std::size_t>(nc), 0.0);
            if (is_cascade) {
                for (int j = 0; j < nc; ++j) {
                    bool amb = false;
                    const double dt = driving_sw_tau(j, amb);
                    if (amb && fl.in_rhs && is_jump_slot)
                        add_unique(extra_at_a_tie, j);
                    flip_tau[static_cast<std::size_t>(j)] = dt;
                }
            } else {
                auto ht = hit_taus.find(surf);
                if (ht != hit_taus.end())
                    flip_tau = ht->second.tau;
            }
            if (fl.in_rhs)
                fl.moves = flip_tau;
            if (fl.in_rhs && !is_jump_slot)
                fl.tau.clear();
            else
                fl.tau = flip_tau; // an event reads one that the system does not
            HeldFlip of = fl;
            of.value = ov;
            if (!is_cascade)
                crossed.add(of, fl, flip_tau);
            else if (!fl.in_rhs)
                followed.push_back(sw_new_all.size());
            root_orig_flips.push_back(of);
            root_new_flips.push_back(fl);
            sw_orig_all.push_back(std::move(of));
            sw_new_all.push_back(std::move(fl));
        }

        // Comoving-frame requirements on moving rooted jumps/bends (issues
        // #1003, #958), as apply_rooted_columns_batch checks them.
        for (const HeldFlip &fl : root_new_flips) {
            if (fl.in_rhs && fl.moves.size() == static_cast<std::size_t>(nc))
                host.check_root_comoving(t_evt, fl.moves);
        }

        // 3. G7 steps 3-5: fire events with step-4 branch re-reads.
        const std::vector<HeldEventStop> empty_ev_stops;
        const std::vector<HeldEventStop> &sched_ev_stops =
            (sched_stop != nullptr && sched_stop->instant != nullptr)
                ? sched_stop->instant->event_stops
                : empty_ev_stops;
        std::vector<int> moved_events;
        std::vector<SettledSurface> ev_settled_surfaces;
        std::vector<HeldFlip> ev_step4_orig;
        std::vector<HeldFlip> ev_step4_new;
        bool ev_step4_rhs = false;
        auto on_after_fire = [&](int fired_ei) {
            if (host.event_moves_schedule(fired_ei)) {
                moved_events.push_back(fired_ei);
                HeldRescheduleResult rr = host.reschedule(t_evt, t_last, integ.state(), nullptr,
                                                          {fired_ei}, /*with_future=*/false);
                if (!rr.immediate_flips.empty()) {
                    for (const HeldFlip &fl : rr.immediate_flips) {
                        HeldFlip of = fl;
                        of.value = host.branch(fl.slot);
                        ev_step4_orig.push_back(std::move(of));
                        ev_step4_new.push_back(fl);
                    }
                    host.flip(rr.immediate_flips);
                    replanned(t_evt, rr);
                    bool dep_rhs = false;
                    host.update_dependents(t_evt, integ.state(), dep_rhs);
                    integ.parameters_changed();
                    ev_step4_rhs = true;
                }
            }
            if (has_roots) {
                host.note_event_on_surface(t_evt, integ.state(), fired_ei);
                bool rrhs = false;
                bool rch = false;
                std::vector<double> rlim;
                bool has_rlim = false;
                RootSettleInfo ev_si;
                settle_roots(integ, host, plan, t_evt, integ.state(), {}, rrhs, rch, rlim, has_rlim,
                             /*allow_second_order_cascade=*/true, &ev_si);
                for (auto &ss : ev_si.surfaces)
                    ev_settled_surfaces.push_back(std::move(ss));
                for (std::size_t idx = 0; idx < ev_si.changed_flips.size(); ++idx) {
                    HeldFlip of = ev_si.changed_flips[idx];
                    of.value = ev_si.changed_old[idx];
                    ev_step4_orig.push_back(std::move(of));
                    ev_step4_new.push_back(ev_si.changed_flips[idx]);
                }
                ev_step4_rhs = ev_step4_rhs || rrhs;
                root_ch = root_ch || rch;
                if (has_rlim) {
                    lim = std::move(rlim);
                    has_lim = true;
                }
            }
        };
        std::vector<int> fired_events;
        std::vector<HeldEventFireInfo> fire_records;
        const bool any_ev_fired =
            fire_as_written(t_evt, sched_ev_stops, event_hits, {}, root_tol,
                            /*on_crossing=*/true, on_after_fire, fired_events, &fire_records);

        const bool any_rhs = sched_rhs || root_rhs || ev_step4_rhs;
        if (!has_sched_flips && !has_real_sw_hit && settle_info.changed_flips.empty() &&
            !any_ev_fired && extra_no_tau.empty() && extra_at_a_tie.empty()) {
            host.sync_event_roots();
            if (restart)
                integ.restart(t_evt, integ.state(), s_before.data());
            return;
        }

        const std::vector<double> x_after(integ.state(), integ.state() + n);
        // Save current post-batch branch values for order-commutation probes.
        std::vector<HeldFlip> sw_all_after;
        std::vector<HeldFlip> sw_all_before;
        {
            std::map<int, double> orig_by_slot;
            std::map<int, double> after_by_slot;
            for (const HeldFlip &of : sw_orig_all)
                orig_by_slot.emplace(of.slot, of.value);
            for (const HeldFlip &of : ev_step4_orig)
                orig_by_slot.emplace(of.slot, of.value);
            for (const auto &[slot, ov] : orig_by_slot) {
                sw_all_before.push_back(HeldFlip{slot, ov, true, {}, {}});
                sw_all_after.push_back(HeldFlip{slot, host.branch(slot), true, {}, {}});
            }
        }
        auto restore_post_branches = [&]() {
            if (!sw_all_after.empty()) {
                host.flip(sw_all_after);
                bool dep_rhs = false;
                host.update_dependents(t_evt, x_after.data(), dep_rhs);
                integ.parameters_changed();
            }
        };

        // 4. Resolve each primary event's τ vector (length nc).
        std::optional<Followers> followers;
        if (any_ev_fired)
            add_flips_just_before(crossed, last_sched_any, plan, t0, t_evt, root_tol, nc);
        if (any_ev_fired && !crossed.after.empty()) {
            followers.emplace(integ, host, plan, t_evt, x_before, sw_all_before, crossed);
            for (const std::size_t k : followed) {
                HeldFlip &fl = sw_new_all[k];
                if (auto speed = followers->speed_of(
                        [&] { return same_value(host.branch(fl.slot), fl.value); }, extra_at_a_tie))
                    fl.tau = std::move(*speed);
            }
        }
        std::map<int, std::vector<double>> ev_tau_map;
        auto tau_for_event = [&](int ei) -> const std::vector<double> & {
            auto it = ev_tau_map.find(ei);
            if (it != ev_tau_map.end())
                return it->second;
            std::vector<double> tv(static_cast<std::size_t>(nc), 0.0);
            bool found_tau = false;
            for (const HeldEventStop &st : sched_ev_stops) {
                if (st.event_idx == ei && !st.tau.empty()) {
                    if (st.tau.size() == static_cast<std::size_t>(nc))
                        tv = st.tau;
                    found_tau = true;
                    break;
                }
            }
            // First, for a switch that moves a threshold past the state looks like a crossing to a
            // root search.
            if (!found_tau && followers.has_value()) {
                const auto own_crossing = [&] {
                    return host.eval_event_root_tau(ei, t_evt, t_span, x_before.data(),
                                                    s_before.data(), f_before, f_before_scale,
                                                    f_before_terms);
                };
                if (auto speed =
                        followers->speed_of_event(ei, root_tol, own_crossing, extra_at_a_tie)) {
                    tv = std::move(*speed);
                    found_tau = true;
                }
            }
            if (!found_tau) {
                auto rit = ev_root_taus.find(ei);
                if (rit != ev_root_taus.end() &&
                    rit->second.tau.size() == static_cast<std::size_t>(nc)) {
                    tv = rit->second.tau;
                    found_tau = true;
                }
            }
            if (!found_tau && next_sched_stop != nullptr && next_sched_stop->instant != nullptr &&
                host.one_instant(t_evt, next_sched_stop->t)) {
                for (const HeldEventStop &st : next_sched_stop->instant->event_stops) {
                    if (st.event_idx == ei && st.tau.size() == static_cast<std::size_t>(nc)) {
                        tv = st.tau;
                        found_tau = true;
                        break;
                    }
                }
            }
            if (!found_tau &&
                std::none_of(sched_ev_stops.begin(), sched_ev_stops.end(),
                             [&](const HeldEventStop &st) { return st.event_idx == ei; }))
                speed_just_past(crossed, last_event, t_evt, tv);
            return ev_tau_map.emplace(ei, std::move(tv)).first->second;
        };

        bool any_ev_tau_moves = false;
        for (const HeldEventFireInfo &fr : fire_records) {
            if (fr.is_cascade)
                continue;
            const auto &tv = tau_for_event(fr.event_idx);
            for (double v : tv) {
                if (v != 0.0 || !std::isfinite(v)) {
                    any_ev_tau_moves = true;
                    break;
                }
            }
        }

        if (followers.has_value())
            followers->put_back(x_after);

        // Build crossing::Fire Jacobians for every executed immediate fire.
        std::vector<crossing::Fire> fires(fire_records.size());
        std::vector<std::vector<char>> step4_assigned_before(fire_records.size());
        std::vector<std::vector<char>> step4_species_moves(fire_records.size());
        {
            std::vector<char> assigned_before(static_cast<std::size_t>(n), 0);
            std::vector<char> species_moves(static_cast<std::size_t>(n), 0);
            for (int si = 0; si < n; ++si) {
                const auto usi = static_cast<std::size_t>(si);
                if (any_ev_tau_moves && f_before[usi] != 0.0) {
                    species_moves[usi] = 1;
                    continue;
                }
                for (int j = 0; j < nc; ++j) {
                    if (s_before[static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + usi] !=
                        0.0) {
                        species_moves[usi] = 1;
                        break;
                    }
                }
            }
            for (std::size_t fi = 0; fi < fire_records.size(); ++fi) {
                step4_assigned_before[fi] = assigned_before;
                step4_species_moves[fi] = species_moves;
                host.build_event_fire_jacobian(t_evt, fire_records[fi], x_before, assigned_before,
                                               species_moves, any_ev_tau_moves, fires[fi]);
                fires[fi].place = fi;
                for (std::size_t row : fires[fi].rows) {
                    assigned_before[row] = 1;
                    species_moves[row] = 1;
                }
            }
        }

        // Compute f⁺ on post-batch state x⁺ and post-batch branches b⁺.
        std::vector<double> f_after(static_cast<std::size_t>(n), 0.0);
        if (has_lim) {
            f_after = lim;
        } else {
            integ.flows(t_evt, x_after.data(), f_after.data());
            if (has_sched_flips && !all_finite(f_after)) {
                land_clocks(integ, host, *sched_stop->instant, t_evt, f_after);
            }
        }
        // At the run's last output nothing steps on f⁺, and only a column whose
        // crossing moves reads it (f⁺·τ), as apply_stop reads it there: the
        // others have their row though a branch is not finite past it.
        const auto a_tau_moves = [](const HeldFlip &fl) {
            return fl.in_rhs &&
                   std::any_of(fl.tau.begin(), fl.tau.end(), [](double tau) { return tau != 0.0; });
        };
        if ((steps_on && (any_rhs || root_ch || any_ev_fired)) || any_ev_tau_moves ||
            std::any_of(sw_new_all.begin(), sw_new_all.end(), a_tau_moves))
            host.require_finite(t_evt, x_after.data(), f_after.data(), nullptr);
        else if (!all_finite(f_after))
            std::fill(f_after.begin(), f_after.end(), 0.0);

        // 5. Same-instant switch+switch coupling checks (same as apply_rooted_columns_batch).
        if (has_sched_flips && sched_rhs && has_real_sw_hit && root_rhs &&
            !root_new_flips.empty()) {
            check_d15_pair(integ, host, plan, t_evt, x_before.data(), root_orig_flips,
                           root_new_flips, root_hit_surfaces, sched_orig, sched_new, {},
                           extra_at_a_tie);
            restore_post_branches();
        }
        if (has_real_sw_hit && root_rhs && root_hit_surfaces.size() >= 2) {
            std::map<int, std::pair<std::vector<HeldFlip>, std::vector<HeldFlip>>> by_surf;
            for (std::size_t idx = 0; idx < settle_info.changed_flips.size(); ++idx) {
                const int surf = settle_info.changed_surface[idx];
                if (surf < 0 || hit_taus.find(surf) == hit_taus.end())
                    continue;
                by_surf[surf].first.push_back(root_orig_flips[idx]);
                by_surf[surf].second.push_back(root_new_flips[idx]);
            }
            std::vector<int> surfs;
            for (const auto &kv : by_surf)
                surfs.push_back(kv.first);
            for (std::size_t a = 0; a < surfs.size(); ++a) {
                for (std::size_t b = a + 1; b < surfs.size(); ++b) {
                    check_d15_pair(integ, host, plan, t_evt, x_before.data(),
                                   by_surf[surfs[a]].first, by_surf[surfs[a]].second, {surfs[a]},
                                   by_surf[surfs[b]].first, by_surf[surfs[b]].second, {surfs[b]},
                                   extra_at_a_tie);
                }
            }
            restore_post_branches();
        }

        // Helper: check D15 switch vs event near-tie commutation.
        auto check_d15_sw_ev =
            [&](const std::vector<HeldFlip> &sw_o, const std::vector<HeldFlip> &sw_n,
                const std::vector<int> &sw_surfs, const std::vector<double> &ev_x0,
                const std::vector<double> &ev_x1, const std::vector<double> &ev_t_vec,
                const std::vector<crossing::Fire> &ev_fires) {
                if (sw_o.empty() || ev_t_vec.size() != static_cast<std::size_t>(nc))
                    return;
                std::vector<int> sep_cols;
                for (int j = 0; j < nc; ++j) {
                    bool differs = false;
                    for (const HeldFlip &fl : sw_n) {
                        if (!fl.in_rhs)
                            continue;
                        const double ts = tau_of(fl, j) != 0.0 || !std::isfinite(tau_of(fl, j))
                                              ? tau_of(fl, j)
                                              : moves_of(fl, j);
                        if (!std::isfinite(ts) ||
                            !std::isfinite(ev_t_vec[static_cast<std::size_t>(j)]) ||
                            !taus_agree(ts, ev_t_vec[static_cast<std::size_t>(j)])) {
                            differs = true;
                            break;
                        }
                    }
                    if (differs)
                        sep_cols.push_back(j);
                }
                if (sep_cols.empty())
                    return;
                bool non_commuting = false;
                // Does the event write a species read by any of sw_surfs?
                for (int r : sw_surfs) {
                    if (r < 0 || r >= host.n_roots())
                        continue;
                    for (const HeldPartial &gp : plan.roots[static_cast<std::size_t>(r)].gx) {
                        const auto u = static_cast<std::size_t>(gp.species);
                        if (ev_x0[u] != ev_x1[u]) {
                            non_commuting = true;
                            break;
                        }
                    }
                    if (non_commuting)
                        break;
                }
                if (!non_commuting) {
                    // Check flow commutation across (sw_o, sw_n) x (ev_x0, ev_x1)
                    // and whether any event fire has h_x != I on a species whose flow jumps.
                    std::vector<double> f00(static_cast<std::size_t>(n), 0.0);
                    std::vector<double> f10(static_cast<std::size_t>(n), 0.0);
                    std::vector<double> f01(static_cast<std::size_t>(n), 0.0);
                    std::vector<double> f11(static_cast<std::size_t>(n), 0.0);
                    auto eval_on = [&](const std::vector<HeldFlip> &fls,
                                       const std::vector<double> &xv, std::vector<double> &out_f) {
                        host.flip(fls);
                        bool dep_rhs = false;
                        host.update_dependents(t_evt, xv.data(), dep_rhs);
                        integ.parameters_changed();
                        integ.flows(t_evt, xv.data(), out_f.data());
                    };
                    eval_on(sw_o, ev_x0, f00);
                    eval_on(sw_n, ev_x0, f10);
                    eval_on(sw_o, ev_x1, f01);
                    eval_on(sw_n, ev_x1, f11);
                    restore_post_branches();
                    for (int i = 0; i < n && !non_commuting; ++i) {
                        const auto ui = static_cast<std::size_t>(i);
                        if (!std::isfinite(f00[ui]) || !std::isfinite(f10[ui]) ||
                            !std::isfinite(f01[ui]) || !std::isfinite(f11[ui])) {
                            non_commuting = true;
                            break;
                        }
                        crossing::Sum c;
                        c.value = (f00[ui] - f10[ui]) - (f01[ui] - f11[ui]);
                        c.scale = std::fabs(f00[ui]) + std::fabs(f10[ui]) + std::fabs(f01[ui]) +
                                  std::fabs(f11[ui]);
                        c.terms = (f00[ui] != 0.0 ? 1 : 0) + (f10[ui] != 0.0 ? 1 : 0) +
                                  (f01[ui] != 0.0 ? 1 : 0) + (f11[ui] != 0.0 ? 1 : 0);
                        if (!crossing::zero_to_within_rounding(c))
                            non_commuting = true;
                    }
                    if (!non_commuting) {
                        for (const crossing::Fire &fire : ev_fires) {
                            for (std::size_t r = 0; r < fire.rows.size() && !non_commuting; ++r) {
                                const std::size_t krow = fire.rows[r];
                                double h_df = 0.0;
                                for (int j = 0; j < n; ++j) {
                                    const auto uj = static_cast<std::size_t>(j);
                                    h_df += fire.h_x[r * static_cast<std::size_t>(n) + uj] *
                                            (f00[uj] - f10[uj]);
                                }
                                const double df_k = f01[krow] - f11[krow];
                                crossing::Sum diff;
                                diff.value = h_df - df_k;
                                diff.scale = std::fabs(h_df) + std::fabs(df_k);
                                diff.terms = (h_df != 0.0 ? 1 : 0) + (df_k != 0.0 ? 1 : 0);
                                const double rel_tol = host.event_jump_rel_tol();
                                const bool within_fd =
                                    rel_tol > 0.0 &&
                                    std::fabs(diff.value) <=
                                        rel_tol * std::max(std::fabs(h_df), std::fabs(df_k));
                                if (!crossing::zero_to_within_rounding(diff) && !within_fd)
                                    non_commuting = true;
                            }
                        }
                    }
                }
                if (non_commuting) {
                    for (int j : sep_cols)
                        add_unique(extra_at_a_tie, j);
                }
            };

        // 6. D15 near-tie checks (state switches <-> events, and state switches <-> scheduled).
        const double sw_band = std::max(root_tol, held::kHeldOrderBand * max_sw_sigma_t);
        const double ev_band = std::max(root_tol, held::kHeldOrderBand * max_ev_sigma_t);
        if (has_real_sw_hit && root_rhs && !root_new_flips.empty()) {
            if (last_sched.valid && t_evt > last_sched.t && t_evt - last_sched.t <= sw_band) {
                check_d15_pair(integ, host, plan, t_evt, x_after.data(), root_orig_flips,
                               root_new_flips, root_hit_surfaces, last_sched.orig_flips,
                               last_sched.new_flips, {}, extra_at_a_tie);
                restore_post_branches();
            }
            if (last_root.valid && t_evt > last_root.t &&
                t_evt - last_root.t <= std::max(sw_band, last_root.band)) {
                bool same_surf = false;
                for (int r : root_hit_surfaces)
                    if (std::find(last_root.surfaces.begin(), last_root.surfaces.end(), r) !=
                        last_root.surfaces.end())
                        same_surf = true;
                if (!same_surf) {
                    check_d15_pair(integ, host, plan, t_evt, x_after.data(), root_orig_flips,
                                   root_new_flips, root_hit_surfaces, last_root.orig_flips,
                                   last_root.new_flips, last_root.surfaces, extra_at_a_tie);
                    restore_post_branches();
                }
            }
            if (last_event.valid && t_evt > last_event.t &&
                t_evt - last_event.t <= std::max(sw_band, last_event.band)) {
                check_d15_sw_ev(root_orig_flips, root_new_flips, root_hit_surfaces,
                                last_event.x_before, last_event.x_after, last_event.tau,
                                last_event.fires);
            }
            if (next_sched_stop != nullptr && next_sched_stop->instant != nullptr &&
                next_sched_stop->t > t_evt && next_sched_stop->t - t_evt <= sw_band) {
                if (!next_sched_stop->instant->flips.empty()) {
                    std::vector<HeldFlip> ns_orig, ns_new;
                    for (const HeldFlip &fl : next_sched_stop->instant->flips) {
                        HeldFlip of = fl;
                        of.value = host.branch(fl.slot);
                        ns_orig.push_back(std::move(of));
                        ns_new.push_back(fl);
                    }
                    check_d15_pair(integ, host, plan, t_evt, x_after.data(), root_orig_flips,
                                   root_new_flips, root_hit_surfaces, ns_orig, ns_new, {},
                                   extra_at_a_tie);
                    restore_post_branches();
                }
                if (!next_sched_stop->instant->event_stops.empty()) {
                    for (const HeldEventStop &es : next_sched_stop->instant->event_stops) {
                        std::vector<double> tv(static_cast<std::size_t>(nc), 0.0);
                        if (es.tau.size() == static_cast<std::size_t>(nc))
                            tv = es.tau;
                        std::vector<double> x_sim;
                        host.eval_events_map(next_sched_stop->t, x_after, {es.event_idx}, x_sim);
                        check_d15_sw_ev(root_orig_flips, root_new_flips, root_hit_surfaces, x_after,
                                        x_sim, tv, {});
                    }
                }
            }
        }
        if (any_ev_fired && !fire_records.empty() && last_root.valid && t_evt > last_root.t &&
            t_evt - last_root.t <= std::max(ev_band, last_root.band)) {
            std::vector<double> ev_tv(static_cast<std::size_t>(nc), 0.0);
            for (const HeldEventFireInfo &fr : fire_records) {
                if (!fr.is_cascade) {
                    ev_tv = tau_for_event(fr.event_idx);
                    break;
                }
            }
            check_d15_sw_ev(last_root.orig_flips, last_root.new_flips, last_root.surfaces, x_before,
                            x_after, ev_tv, fires);
        }
        // A scheduled stop arriving within a recent state crossing's D15 band,
        // as apply_rooted_columns_batch's step 6d checks it: an intervening
        // stop (an event's, a non-RHS switch's or a smooth pulse's) sat between
        // them, so the crossing's own look at the next stop did not see this one.
        if (has_sched_flips && sched_rhs && last_root.valid && t_evt > last_root.t &&
            t_evt - last_root.t <= last_root.band) {
            check_d15_pair(integ, host, plan, t_evt, x_before.data(), sched_orig, sched_new, {},
                           last_root.orig_flips, last_root.new_flips, last_root.surfaces,
                           extra_at_a_tie);
            restore_post_branches();
        }
        // Map each fire to its primary root fire index (so cascades stay grouped with their
        // primary). Shared by the #2376 moved-fire commutation check and Step 7.
        std::vector<std::size_t> fire_primary(fire_records.size(), 0);
        for (std::size_t fi = 0; fi < fire_records.size(); ++fi) {
            if (!fire_records[fi].is_cascade || !fire_records[fi].armed_by.has_value())
                fire_primary[fi] = fi;
            else
                fire_primary[fi] = fire_primary[*fire_records[fi].armed_by];
        }

        // Issue #2376: a strict event fire moved 1 ulp past its crossing checks
        // commutation against any scheduled switch flips 1 ulp earlier, grouped
        // per column by crossing speed (flows/step-4 switches, assigned values,
        // assignment Jacobians, cascade/primary triggers, and event priorities).
        if (any_ev_fired && !fire_records.empty() && last_sched_any.valid &&
            std::nextafter(last_sched_any.t, std::numeric_limits<double>::infinity()) == t_evt) {
            std::set<int> moved_ev_ids;
            for (const HeldEventStop &es : sched_ev_stops) {
                if (es.moved_from_crossing)
                    moved_ev_ids.insert(es.event_idx);
            }
            if (!moved_ev_ids.empty()) {
                std::set<int> ev_step4_slots;
                for (const HeldFlip &fl : ev_step4_new)
                    ev_step4_slots.insert(fl.slot);

                auto restore_all_post = [&](const std::vector<HeldFlip> &g_new) {
                    if (!g_new.empty())
                        host.flip(g_new);
                    if (!sw_all_after.empty())
                        host.flip(sw_all_after);
                    bool dep_rhs = false;
                    host.update_dependents(t_evt, x_after.data(), dep_rhs);
                    integ.parameters_changed();
                };

                auto sw_ev_flows_commute =
                    [&](const std::vector<HeldFlip> &g_rhs_orig,
                        const std::vector<HeldFlip> &g_rhs_new,
                        const std::vector<double> &x_ev_before,
                        const std::vector<double> &x_ev_after,
                        const std::vector<std::size_t> &m_fire_indices) -> bool {
                    std::vector<double> f00(static_cast<std::size_t>(n), 0.0);
                    std::vector<double> f10(static_cast<std::size_t>(n), 0.0);
                    std::vector<double> f01(static_cast<std::size_t>(n), 0.0);
                    std::vector<double> f11(static_cast<std::size_t>(n), 0.0);
                    auto eval_on = [&](const std::vector<HeldFlip> &base_sw,
                                       const std::vector<HeldFlip> &g_sw,
                                       const std::vector<double> &xv, std::vector<double> &out_f) {
                        if (!base_sw.empty())
                            host.flip(base_sw);
                        host.flip(g_sw);
                        bool dep_rhs = false;
                        host.update_dependents(t_evt, xv.data(), dep_rhs);
                        integ.parameters_changed();
                        integ.flows(t_evt, xv.data(), out_f.data());
                    };
                    eval_on(sw_all_before, g_rhs_orig, x_ev_before, f00);
                    eval_on(sw_all_before, g_rhs_new, x_ev_before, f10);
                    eval_on(sw_all_after, g_rhs_orig, x_ev_after, f01);
                    eval_on(sw_all_after, g_rhs_new, x_ev_after, f11);
                    restore_all_post(g_rhs_new);

                    std::vector<double> v0(static_cast<std::size_t>(n), 0.0);
                    for (int i = 0; i < n; ++i) {
                        const auto ui = static_cast<std::size_t>(i);
                        if (!std::isfinite(f00[ui]) || !std::isfinite(f10[ui]) ||
                            !std::isfinite(f01[ui]) || !std::isfinite(f11[ui]))
                            return false;
                        v0[ui] = f00[ui] - f10[ui];
                    }
                    std::vector<double> v = v0;
                    std::map<std::size_t, std::vector<double>> v_after_fi;
                    std::vector<char> assigned(static_cast<std::size_t>(n), 0);
                    for (std::size_t fi : m_fire_indices) {
                        const crossing::Fire &fire = fires[fi];
                        const std::vector<double> *src_ptr = &v;
                        if (fire.reads_trigger_time) {
                            if (fire.armed_by.has_value()) {
                                auto it = v_after_fi.find(*fire.armed_by);
                                src_ptr = (it != v_after_fi.end()) ? &it->second : &v0;
                            } else {
                                src_ptr = &v0;
                            }
                        }
                        const std::vector<double> &src = *src_ptr;
                        std::vector<double> v_next = v;
                        for (std::size_t r = 0; r < fire.rows.size(); ++r) {
                            const std::size_t krow = fire.rows[r];
                            double h_df = 0.0;
                            for (int c = 0; c < n; ++c) {
                                const auto uc = static_cast<std::size_t>(c);
                                h_df += fire.h_x[r * static_cast<std::size_t>(n) + uc] * src[uc];
                            }
                            v_next[krow] = h_df;
                            assigned[krow] = 1;
                        }
                        v = std::move(v_next);
                        v_after_fi[fi] = v;
                    }
                    const double rel_tol = host.event_jump_rel_tol();
                    for (int i = 0; i < n; ++i) {
                        const auto ui = static_cast<std::size_t>(i);
                        const double df_after = f01[ui] - f11[ui];
                        if (!std::isfinite(v[ui]))
                            return false;
                        crossing::Sum diff;
                        diff.value = v[ui] - df_after;
                        if (!assigned[ui]) {
                            diff.scale = std::fabs(f00[ui]) + std::fabs(f10[ui]) +
                                         std::fabs(f01[ui]) + std::fabs(f11[ui]);
                            diff.terms = (f00[ui] != 0.0 ? 1 : 0) + (f10[ui] != 0.0 ? 1 : 0) +
                                         (f01[ui] != 0.0 ? 1 : 0) + (f11[ui] != 0.0 ? 1 : 0);
                            if (!crossing::zero_to_within_rounding(diff))
                                return false;
                        } else {
                            diff.scale = std::fabs(v[ui]) + std::fabs(df_after);
                            diff.terms = (v[ui] != 0.0 ? 1 : 0) + (df_after != 0.0 ? 1 : 0);
                            const bool within_fd =
                                rel_tol > 0.0 &&
                                std::fabs(diff.value) <=
                                    rel_tol * std::max(std::fabs(v[ui]), std::fabs(df_after));
                            if (!crossing::zero_to_within_rounding(diff) && !within_fd)
                                return false;
                        }
                    }
                    return true;
                };

                auto vals_match = [](double a, double b, double rel_tol) -> bool {
                    if (!std::isfinite(a) || !std::isfinite(b))
                        return false;
                    crossing::Sum diff;
                    diff.value = a - b;
                    diff.scale = std::fabs(a) + std::fabs(b);
                    diff.terms = (a != 0.0 ? 1 : 0) + (b != 0.0 ? 1 : 0);
                    if (crossing::zero_to_within_rounding(diff))
                        return true;
                    return rel_tol > 0.0 &&
                           std::fabs(diff.value) <= rel_tol * std::max(std::fabs(a), std::fabs(b));
                };

                // Collect primary moved fires that actually executed.
                std::vector<std::size_t> moved_primaries;
                for (std::size_t pfi = 0; pfi < fire_records.size(); ++pfi) {
                    if (fire_records[pfi].is_cascade)
                        continue;
                    const int pei = fire_records[pfi].event_idx;
                    if (moved_ev_ids.count(pei) == 0)
                        continue;
                    if (tau_for_event(pei).size() == static_cast<std::size_t>(nc))
                        moved_primaries.push_back(pfi);
                }

                for (int j = 0; j < nc; ++j) {
                    if (std::find(extra_at_a_tie.begin(), extra_at_a_tie.end(), j) !=
                        extra_at_a_tie.end())
                        continue;

                    // Partition moved primary fires by their crossing speed tv_j in column j.
                    struct MovedGroup {
                        double tv = 0.0;
                        std::set<std::size_t> primaries;
                    };
                    std::vector<MovedGroup> m_groups;
                    for (std::size_t pfi : moved_primaries) {
                        const double tv_j =
                            tau_for_event(fire_records[pfi].event_idx)[static_cast<std::size_t>(j)];
                        bool placed = false;
                        if (std::isfinite(tv_j)) {
                            for (MovedGroup &mg : m_groups) {
                                if (std::isfinite(mg.tv) && taus_agree(mg.tv, tv_j)) {
                                    mg.primaries.insert(pfi);
                                    placed = true;
                                    break;
                                }
                            }
                        }
                        if (!placed) {
                            MovedGroup mg;
                            mg.tv = tv_j;
                            mg.primaries.insert(pfi);
                            m_groups.push_back(std::move(mg));
                        }
                    }

                    bool refused_j = false;
                    for (const MovedGroup &mg : m_groups) {
                        if (refused_j)
                            break;
                        const double tv_j = mg.tv;
                        std::vector<std::size_t> m_fire_indices;
                        std::set<int> m_moved_slots;
                        for (std::size_t fi = 0; fi < fire_records.size(); ++fi) {
                            if (mg.primaries.count(fire_primary[fi]) > 0) {
                                m_fire_indices.push_back(fi);
                                const int ei = fire_records[fi].event_idx;
                                if (ei >= 0 &&
                                    static_cast<std::size_t>(ei) < plan.event_meta.size()) {
                                    for (int sl :
                                         plan.event_meta[static_cast<std::size_t>(ei)].moved_slots)
                                        m_moved_slots.insert(sl);
                                }
                            }
                        }
                        if (m_fire_indices.empty())
                            continue;

                        // Reconstruct M's pre- and post-state when non-M fires also ran at t_evt.
                        std::vector<double> x_ev_before = x_before;
                        std::vector<double> x_ev_after = x_after;
                        if (m_fire_indices.size() != fire_records.size()) {
                            std::vector<double> x_cur = x_before;
                            std::map<std::size_t, std::vector<double>> x_after_fi;
                            auto read_state_for =
                                [&](std::size_t fi) -> const std::vector<double> & {
                                if (!fire_records[fi].from_trigger_time)
                                    return x_cur;
                                if (fire_records[fi].read_after.has_value()) {
                                    auto it = x_after_fi.find(*fire_records[fi].read_after);
                                    if (it != x_after_fi.end())
                                        return it->second;
                                }
                                return x_before;
                            };
                            const std::size_t first_m = m_fire_indices.front();
                            for (std::size_t fi = 0; fi < first_m; ++fi) {
                                host.eval_event_apply(t_evt, read_state_for(fi),
                                                      fire_records[fi].event_idx, x_cur);
                                x_after_fi[fi] = x_cur;
                            }
                            x_ev_before = x_cur;
                            for (std::size_t fi : m_fire_indices) {
                                host.eval_event_apply(t_evt, read_state_for(fi),
                                                      fire_records[fi].event_idx, x_cur);
                                x_after_fi[fi] = x_cur;
                            }
                            x_ev_after = x_cur;
                        }

                        // Partition separating flips from last_sched_any by crossing speed ts.
                        struct SwGroup {
                            double ts = 0.0;
                            std::vector<std::size_t> indices;
                        };
                        std::vector<SwGroup> sw_groups;
                        for (std::size_t k = 0; k < last_sched_any.new_flips.size(); ++k) {
                            const HeldFlip &fl = last_sched_any.new_flips[k];
                            const double t_fl = tau_of(fl, j);
                            const double m_fl = moves_of(fl, j);
                            const double ts = (t_fl != 0.0 || !std::isfinite(t_fl)) ? t_fl : m_fl;
                            if (!std::isfinite(ts) || !std::isfinite(tv_j) ||
                                !taus_agree(ts, tv_j)) {
                                bool placed = false;
                                if (std::isfinite(ts)) {
                                    for (SwGroup &sg : sw_groups) {
                                        if (std::isfinite(sg.ts) && taus_agree(sg.ts, ts)) {
                                            sg.indices.push_back(k);
                                            placed = true;
                                            break;
                                        }
                                    }
                                }
                                if (!placed) {
                                    SwGroup sg;
                                    sg.ts = ts;
                                    sg.indices.push_back(k);
                                    sw_groups.push_back(std::move(sg));
                                }
                            }
                        }

                        const bool need_ht = (tv_j != 0.0 || !std::isfinite(tv_j));
                        const double rel_tol = host.event_jump_rel_tol();

                        for (const SwGroup &sg : sw_groups) {
                            std::vector<HeldFlip> g_orig, g_new;
                            std::vector<HeldFlip> g_rhs_orig, g_rhs_new;
                            for (std::size_t k : sg.indices) {
                                const HeldFlip &of = last_sched_any.orig_flips[k];
                                const HeldFlip &nf = last_sched_any.new_flips[k];
                                g_orig.push_back(of);
                                g_new.push_back(nf);
                                if (nf.in_rhs) {
                                    g_rhs_orig.push_back(of);
                                    g_rhs_new.push_back(nf);
                                }
                            }

                            bool commutes = true;
                            // 1. RHS slot-move & flow/Jacobian commutation.
                            if (!g_rhs_orig.empty()) {
                                for (const HeldFlip &fl : g_rhs_new) {
                                    if (m_moved_slots.count(fl.slot) > 0 ||
                                        ev_step4_slots.count(fl.slot) > 0) {
                                        commutes = false;
                                        break;
                                    }
                                }
                                if (commutes &&
                                    !sw_ev_flows_commute(g_rhs_orig, g_rhs_new, x_ev_before,
                                                         x_ev_after, m_fire_indices)) {
                                    commutes = false;
                                }
                            }

                            // 2. Assigned-value, trigger/cascade, priority, and Jacobian
                            // commutation (catches non-RHS switches, cascades, priorities, bends).
                            if (commutes) {
                                auto replay_on = [&](const std::vector<HeldFlip> &g_sw,
                                                     std::vector<double> &x_out,
                                                     std::vector<char> &trig_before,
                                                     std::vector<char> &rose_any) {
                                    if (!sw_all_before.empty())
                                        host.flip(sw_all_before);
                                    host.flip(g_sw);
                                    bool dep_rhs = false;
                                    host.update_dependents(t_evt, x_ev_before.data(), dep_rhs);
                                    integ.parameters_changed();
                                    host.eval_event_triggers(t_evt, x_before, trig_before);
                                    std::vector<char> trig_prev;
                                    host.eval_event_triggers(t_evt, x_ev_before, trig_prev);
                                    rose_any.assign(trig_prev.size(), 0);
                                    x_out = x_ev_before;
                                    std::map<std::size_t, std::vector<double>> x_after_fi;
                                    std::vector<char> trig_cur;
                                    for (std::size_t fi : m_fire_indices) {
                                        const std::vector<double> *xr_ptr = &x_out;
                                        if (fire_records[fi].from_trigger_time) {
                                            if (fire_records[fi].read_after.has_value()) {
                                                auto it =
                                                    x_after_fi.find(*fire_records[fi].read_after);
                                                xr_ptr = (it != x_after_fi.end()) ? &it->second
                                                                                  : &x_ev_before;
                                            } else {
                                                xr_ptr = &x_before;
                                            }
                                        }
                                        host.eval_event_apply(t_evt, *xr_ptr,
                                                              fire_records[fi].event_idx, x_out);
                                        x_after_fi[fi] = x_out;
                                        bool dep_rhs = false;
                                        host.update_dependents(t_evt, x_out.data(), dep_rhs);
                                        host.eval_event_triggers(t_evt, x_out, trig_cur);
                                        for (std::size_t ei = 0; ei < trig_cur.size(); ++ei) {
                                            if (!trig_prev[ei] && trig_cur[ei])
                                                rose_any[ei] = 1;
                                        }
                                        trig_prev = trig_cur;
                                    }
                                };

                                std::vector<double> x_old, x_new;
                                std::vector<char> trig_before_old, trig_before_new;
                                std::vector<char> rose_old, rose_new;
                                replay_on(g_orig, x_old, trig_before_old, rose_old);
                                replay_on(g_new, x_new, trig_before_new, rose_new);

                                // 2a-i: assigned values.
                                for (int i = 0; i < n && commutes; ++i) {
                                    const auto ui = static_cast<std::size_t>(i);
                                    if (!std::isfinite(x_old[ui]) || !std::isfinite(x_new[ui])) {
                                        commutes = false;
                                        break;
                                    }
                                    crossing::Sum xdiff;
                                    xdiff.value = x_old[ui] - x_new[ui];
                                    xdiff.scale = std::fabs(x_old[ui]) + std::fabs(x_new[ui]) +
                                                  std::fabs(x_ev_before[ui]);
                                    xdiff.terms = 3;
                                    if (!crossing::zero_to_within_rounding(xdiff))
                                        commutes = false;
                                }

                                // 2a-ii: cascade rising edges and primary trigger truth.
                                if (commutes) {
                                    if (rose_old != rose_new) {
                                        commutes = false;
                                    } else {
                                        for (std::size_t fi : m_fire_indices) {
                                            if (fire_records[fi].is_cascade)
                                                continue;
                                            const int pei = fire_records[fi].event_idx;
                                            if (pei >= 0 &&
                                                static_cast<std::size_t>(pei) <
                                                    trig_before_old.size() &&
                                                static_cast<std::size_t>(pei) <
                                                    trig_before_new.size() &&
                                                trig_before_old[static_cast<std::size_t>(pei)] !=
                                                    trig_before_new[static_cast<std::size_t>(
                                                        pei)]) {
                                                commutes = false;
                                                break;
                                            }
                                        }
                                    }
                                }

                                // 2b: event priority invariance when multiple events fire.
                                if (commutes && fire_records.size() >= 2) {
                                    for (std::size_t fi = 0; fi < fire_records.size() && commutes;
                                         ++fi) {
                                        if (!sw_all_before.empty())
                                            host.flip(sw_all_before);
                                        host.flip(g_orig);
                                        bool dep_rhs = false;
                                        host.update_dependents(
                                            t_evt, fire_records[fi].x_at_read.data(), dep_rhs);
                                        const double p_old = host.eval_event_priority(
                                            t_evt, fire_records[fi].x_at_read,
                                            fire_records[fi].event_idx);
                                        host.flip(g_new);
                                        host.update_dependents(
                                            t_evt, fire_records[fi].x_at_read.data(), dep_rhs);
                                        const double p_new = host.eval_event_priority(
                                            t_evt, fire_records[fi].x_at_read,
                                            fire_records[fi].event_idx);
                                        if (!vals_match(p_old, p_new, 0.0))
                                            commutes = false;
                                    }
                                }

                                // Restore post-event branches & dependents at x_after before 2c.
                                restore_all_post(g_new);

                                // 2c: event assignment Jacobian continuity (catches continuous
                                // bend/kink switches such as piecewise(time - c, time >= c, 0)).
                                if (commutes) {
                                    std::vector<double> s_j0(static_cast<std::size_t>(n), 0.0);
                                    for (int sp = 0; sp < n; ++sp) {
                                        const auto usp = static_cast<std::size_t>(sp);
                                        s_j0[usp] =
                                            s_before[static_cast<std::size_t>(j) *
                                                         static_cast<std::size_t>(n) +
                                                     usp] +
                                            (need_ht && std::isfinite(tv_j) ? f_before[usp] * tv_j
                                                                            : 0.0);
                                    }
                                    std::vector<double> s_j = s_j0;
                                    std::map<std::size_t, std::vector<double>> s_j_after_fi;
                                    for (std::size_t fi : m_fire_indices) {
                                        if (!commutes)
                                            break;
                                        const std::vector<double> *s_read_ptr = &s_j;
                                        if (fire_records[fi].from_trigger_time) {
                                            if (fire_records[fi].read_after.has_value()) {
                                                auto it =
                                                    s_j_after_fi.find(*fire_records[fi].read_after);
                                                s_read_ptr = (it != s_j_after_fi.end())
                                                                 ? &it->second
                                                                 : &s_j0;
                                            } else {
                                                s_read_ptr = &s_j0;
                                            }
                                        }
                                        const std::vector<double> &s_read = *s_read_ptr;
                                        HeldEventFireInfo info_old = fire_records[fi];
                                        if (!info_old.b_at_read.empty()) {
                                            for (const HeldFlip &fl : g_orig) {
                                                if (fl.slot >= 0 &&
                                                    static_cast<std::size_t>(fl.slot) <
                                                        info_old.b_at_read.size())
                                                    info_old.b_at_read[static_cast<std::size_t>(
                                                        fl.slot)] = fl.value;
                                            }
                                            if (!plan.dependents.empty()) {
                                                std::vector<HeldFlip> b_flips;
                                                b_flips.reserve(info_old.b_at_read.size());
                                                for (std::size_t sl = 0;
                                                     sl < info_old.b_at_read.size(); ++sl) {
                                                    b_flips.push_back(
                                                        HeldFlip{static_cast<int>(sl),
                                                                 info_old.b_at_read[sl],
                                                                 true,
                                                                 {},
                                                                 {}});
                                                }
                                                host.flip(b_flips);
                                                bool dep_rhs = false;
                                                host.update_dependents(
                                                    t_evt, info_old.x_at_read.data(), dep_rhs);
                                                for (const HeldDependent &dep : plan.dependents) {
                                                    if (dep.slot >= 0 &&
                                                        static_cast<std::size_t>(dep.slot) <
                                                            info_old.b_at_read.size()) {
                                                        info_old.b_at_read[static_cast<std::size_t>(
                                                            dep.slot)] = host.branch(dep.slot);
                                                    }
                                                }
                                                restore_all_post(g_new);
                                            }
                                        }
                                        crossing::Fire fire_old;
                                        try {
                                            host.build_event_fire_jacobian(
                                                t_evt, info_old, x_before,
                                                step4_assigned_before[fi], step4_species_moves[fi],
                                                need_ht, fire_old);
                                        } catch (const std::exception &) {
                                            commutes = false;
                                            break;
                                        }
                                        const crossing::Fire &fire_new = fires[fi];
                                        if (fire_old.rows.size() != fire_new.rows.size()) {
                                            commutes = false;
                                            break;
                                        }
                                        std::vector<double> s_j_next = s_j;
                                        for (std::size_t r = 0;
                                             r < fire_new.rows.size() && commutes; ++r) {
                                            // Compare h_p[:, j].
                                            const std::size_t hp_idx =
                                                r * static_cast<std::size_t>(nc) +
                                                static_cast<std::size_t>(j);
                                            if (!vals_match(fire_old.h_p[hp_idx],
                                                            fire_new.h_p[hp_idx], rel_tol)) {
                                                commutes = false;
                                                break;
                                            }
                                            // Compare h_t when tv_j moves.
                                            if (need_ht && !vals_match(fire_old.h_t[r],
                                                                       fire_new.h_t[r], rel_tol)) {
                                                commutes = false;
                                                break;
                                            }
                                            // Compare h_x on species moving in column j at read.
                                            double sj_row = fire_new.h_p[hp_idx] +
                                                            (need_ht && std::isfinite(tv_j)
                                                                 ? fire_new.h_t[r] * tv_j
                                                                 : 0.0);
                                            for (int sp = 0; sp < n; ++sp) {
                                                const auto usp = static_cast<std::size_t>(sp);
                                                const std::size_t hx_idx =
                                                    r * static_cast<std::size_t>(n) + usp;
                                                sj_row += fire_new.h_x[hx_idx] * s_read[usp];
                                                const bool sp_moves_j =
                                                    s_read[usp] != 0.0 ||
                                                    (!std::isfinite(tv_j) && f_before[usp] != 0.0);
                                                if (!sp_moves_j)
                                                    continue;
                                                if (!vals_match(fire_old.h_x[hx_idx],
                                                                fire_new.h_x[hx_idx], rel_tol)) {
                                                    commutes = false;
                                                    break;
                                                }
                                            }
                                            s_j_next[fire_new.rows[r]] = sj_row;
                                        }
                                        s_j = std::move(s_j_next);
                                        s_j_after_fi[fi] = s_j;
                                    }
                                    restore_all_post(g_new);
                                }
                            }

                            if (!commutes) {
                                add_unique(extra_at_a_tie, j);
                                refused_j = true;
                                break;
                            }
                        }
                    }
                }
            }
        }

        // 7. G7 step 6: compute s⁺ column by column via crossing::batch_jump.
        std::vector<double> s_after = s_before;
        std::vector<int> at_a_tie = extra_at_a_tie;
        std::vector<int> no_tau = extra_no_tau;
        auto in_vec = [](const std::vector<int> &v, int j) {
            return std::find(v.begin(), v.end(), j) != v.end();
        };

        std::vector<double> primary_ev_tau_col(static_cast<std::size_t>(nc), 0.0);

        for (int j = 0; j < nc; ++j) {
            if (in_vec(no_tau, j) || in_vec(at_a_tie, j))
                continue;

            // Collect all distinct τ values among step-2 in-RHS jump flips and primary fires.
            bool finite = true;
            bool have_tau = false;
            bool multi_tau = false;
            double common_tau = 0.0;
            bool have_ev_tau = false;
            double ev_tau_j = 0.0;

            auto note_tau = [&](double v) {
                if (!std::isfinite(v)) {
                    finite = false;
                    return;
                }
                if (!have_tau) {
                    common_tau = v;
                    have_tau = true;
                } else if (!taus_agree(common_tau, v)) {
                    multi_tau = true;
                }
            };

            for (const HeldFlip &fl : sw_new_all) {
                if (!fl.in_rhs && fire_records.empty())
                    continue;
                note_tau(fl.tau.empty() ? 0.0 : tau_of(fl, j));
            }
            for (std::size_t fi = 0; fi < fire_records.size(); ++fi) {
                if (fire_records[fi].is_cascade)
                    continue;
                const double tv =
                    tau_for_event(fire_records[fi].event_idx)[static_cast<std::size_t>(j)];
                note_tau(tv);
                if (!have_ev_tau) {
                    ev_tau_j = tv;
                    have_ev_tau = true;
                }
            }
            if (have_ev_tau && std::isfinite(ev_tau_j))
                primary_ev_tau_col[static_cast<std::size_t>(j)] = ev_tau_j;

            if (!finite) {
                add_unique(no_tau, j);
                continue;
            }

            const double *sj = s_before.data() + static_cast<std::size_t>(j) * n;

            if (!multi_tau) {
                crossing::Batch b;
                b.n = static_cast<std::size_t>(n);
                b.np = 1;
                b.s_before.assign(sj, sj + n);
                b.f_before = f_before;
                b.f_after = f_after;
                b.tau = {have_tau ? common_tau : 0.0};
                b.fires.reserve(fires.size());
                for (const crossing::Fire &fr : fires) {
                    crossing::Fire cf = fr;
                    cf.h_p.resize(fr.rows.size());
                    for (std::size_t r = 0; r < fr.rows.size(); ++r)
                        cf.h_p[r] =
                            fr.h_p[r * static_cast<std::size_t>(nc) + static_cast<std::size_t>(j)];
                    b.fires.push_back(std::move(cf));
                }
                std::vector<double> got = crossing::batch_jump(b);
                std::copy(got.begin(), got.end(),
                          s_after.begin() + static_cast<std::ptrdiff_t>(j * n));
                continue;
            }

            // Multiple distinct τ in column j (D12 tie: switch+event or multi-event).
            // First check if a step-2 state switch surface is written by an event.
            bool sw_written = false;
            for (int r : root_hit_surfaces) {
                if (r < 0 || r >= host.n_roots())
                    continue;
                for (const HeldPartial &gp : plan.roots[static_cast<std::size_t>(r)].gx) {
                    const auto u = static_cast<std::size_t>(gp.species);
                    if (x_before[u] != x_after[u]) {
                        sw_written = true;
                        break;
                    }
                }
            }
            if (sw_written) {
                add_unique(at_a_tie, j);
                continue;
            }

            // Group step-2 switch flips and primary fires by τ value.
            struct TauGroup {
                double tau = 0.0;
                std::vector<std::size_t> sw_indices;
                std::vector<std::size_t> fire_indices;
                std::vector<int> primary_events;
            };
            std::vector<TauGroup> groups;
            auto find_or_add_group = [&](double tv) -> TauGroup & {
                for (TauGroup &g : groups) {
                    if (taus_agree(g.tau, tv))
                        return g;
                }
                groups.push_back(TauGroup{tv, {}, {}, {}});
                return groups.back();
            };
            for (std::size_t k = 0; k < sw_new_all.size(); ++k) {
                if (!sw_new_all[k].in_rhs && fire_records.empty())
                    continue;
                const double tv = sw_new_all[k].tau.empty() ? 0.0 : tau_of(sw_new_all[k], j);
                find_or_add_group(tv).sw_indices.push_back(k);
            }
            for (std::size_t fi = 0; fi < fire_records.size(); ++fi) {
                const std::size_t pfi = fire_primary[fi];
                const double tv =
                    tau_for_event(fire_records[pfi].event_idx)[static_cast<std::size_t>(j)];
                TauGroup &g = find_or_add_group(tv);
                g.fire_indices.push_back(fi);
                if (!fire_records[fi].is_cascade)
                    g.primary_events.push_back(fire_records[fi].event_idx);
            }
            std::sort(groups.begin(), groups.end(),
                      [](const TauGroup &a, const TauGroup &b) { return a.tau < b.tau; });

            // Multi-event value-commutation check (catches e.g. event_touch_tie[tau=2.5]).
            std::vector<int> order_up, order_down;
            for (const TauGroup &g : groups)
                order_up.insert(order_up.end(), g.primary_events.begin(), g.primary_events.end());
            for (auto it = groups.rbegin(); it != groups.rend(); ++it)
                order_down.insert(order_down.end(), it->primary_events.begin(),
                                  it->primary_events.end());
            if (order_up.size() >= 2 && order_up != order_down &&
                !host.eval_event_orders_commute(t_evt, x_before, order_up, order_down)) {
                add_unique(at_a_tie, j);
                continue;
            }

            // Sensitivity & value commutation check: compose ascending vs descending τ groups.
            std::vector<double> scale(static_cast<std::size_t>(n), 0.0);
            std::vector<double> jump_scale(static_cast<std::size_t>(n), 0.0);
            std::vector<std::size_t> terms(static_cast<std::size_t>(n), 0);
            auto count_flow = [&](const std::vector<double> &fv, double tau) {
                for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
                    const double term = std::fabs(fv[i] * tau);
                    if (term != 0.0) {
                        scale[i] += term;
                        ++terms[i];
                    }
                }
            };
            auto compose_order = [&](bool ascending, std::vector<double> &out_s,
                                     std::vector<double> &out_x) -> bool {
                out_s.assign(sj, sj + n);
                std::vector<double> x_cur = x_before;
                std::vector<double> f_cur = f_before;
                if (!sw_all_before.empty()) {
                    host.flip(sw_all_before);
                    bool dep_rhs = false;
                    host.update_dependents(t_evt, x_cur.data(), dep_rhs);
                    integ.parameters_changed();
                }
                const std::size_t m = groups.size();
                for (std::size_t gi = 0; gi < m; ++gi) {
                    const TauGroup &g = groups[ascending ? gi : (m - 1 - gi)];
                    if (!g.sw_indices.empty()) {
                        std::vector<HeldFlip> gfl;
                        gfl.reserve(g.sw_indices.size());
                        for (std::size_t si : g.sw_indices)
                            gfl.push_back(sw_new_all[si]);
                        host.flip(gfl);
                        bool dep_rhs = false;
                        host.update_dependents(t_evt, x_cur.data(), dep_rhs);
                        integ.parameters_changed();
                    }
                    std::vector<double> x_next = x_cur;
                    if (!g.primary_events.empty()) {
                        host.eval_events_map(t_evt, x_cur, g.primary_events, x_next);
                        if (!ev_step4_new.empty()) {
                            host.flip(ev_step4_new);
                            bool dep_rhs = false;
                            host.update_dependents(t_evt, x_next.data(), dep_rhs);
                            integ.parameters_changed();
                        }
                    }
                    std::vector<double> f_next(static_cast<std::size_t>(n), 0.0);
                    if (gi + 1 == m) {
                        f_next = f_after;
                    } else {
                        integ.flows(t_evt, x_next.data(), f_next.data());
                        if (!all_finite(f_next)) {
                            restore_post_branches();
                            return false;
                        }
                    }
                    count_flow(f_cur, g.tau);
                    count_flow(f_next, g.tau);
                    for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i)
                        jump_scale[i] += std::fabs((f_next[i] - f_cur[i]) * g.tau);

                    crossing::Batch b;
                    b.n = static_cast<std::size_t>(n);
                    b.np = 1;
                    b.s_before = out_s;
                    b.f_before = f_cur;
                    b.f_after = f_next;
                    b.tau = {g.tau};
                    std::map<std::size_t, std::size_t> place_map;
                    for (std::size_t idx = 0; idx < g.fire_indices.size(); ++idx)
                        place_map[g.fire_indices[idx]] = idx;
                    for (std::size_t idx = 0; idx < g.fire_indices.size(); ++idx) {
                        const crossing::Fire &fr = fires[g.fire_indices[idx]];
                        crossing::Fire cf = fr;
                        cf.place = idx;
                        cf.priority.reset();
                        if (cf.armed_by.has_value()) {
                            auto pm = place_map.find(*cf.armed_by);
                            if (pm != place_map.end())
                                cf.armed_by = pm->second;
                            else
                                cf.armed_by.reset();
                        }
                        cf.h_p.resize(fr.rows.size());
                        for (std::size_t r = 0; r < fr.rows.size(); ++r)
                            cf.h_p[r] = fr.h_p[r * static_cast<std::size_t>(nc) +
                                               static_cast<std::size_t>(j)];
                        b.fires.push_back(std::move(cf));
                    }
                    out_s = crossing::batch_jump(b);
                    x_cur = std::move(x_next);
                    f_cur = std::move(f_next);
                }
                out_x = std::move(x_cur);
                restore_post_branches();
                return true;
            };

            std::vector<double> s_up, s_down, x_up, x_down;
            if (!compose_order(true, s_up, x_up) || !compose_order(false, s_down, x_down)) {
                add_unique(at_a_tie, j);
                continue;
            }
            bool agrees = true;
            for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
                crossing::Sum xdiff;
                xdiff.value = x_up[i] - x_down[i];
                xdiff.scale = std::fabs(x_up[i]) + std::fabs(x_down[i]) + std::fabs(x_before[i]);
                xdiff.terms = 3;
                if (!crossing::zero_to_within_rounding(xdiff)) {
                    agrees = false;
                    break;
                }
            }
            const double rel_tol = fires.empty() ? 0.0 : host.event_jump_rel_tol();
            for (std::size_t i = 0; agrees && i < static_cast<std::size_t>(n); ++i) {
                crossing::Sum diff;
                diff.value = s_up[i] - s_down[i];
                diff.scale =
                    scale[i] + 2.0 * std::fabs(sj[i]) + std::fabs(s_up[i]) + std::fabs(s_down[i]);
                diff.terms = terms[i] + 4;
                const bool within_fd =
                    rel_tol > 0.0 && std::fabs(diff.value) <=
                                         rel_tol * std::max({std::fabs(s_up[i]),
                                                             std::fabs(s_down[i]), jump_scale[i]});
                if (!crossing::zero_to_within_rounding(diff) && !within_fd) {
                    agrees = false;
                    break;
                }
            }
            if (!agrees) {
                add_unique(at_a_tie, j);
                continue;
            }
            std::copy(s_up.begin(), s_up.end(),
                      s_after.begin() + static_cast<std::ptrdiff_t>(j * n));
        }

        // 8. G9 surface-landing sensitivity check after step-4 event landings
        //    (e.g. `surface_event`: refuses `xr`/`th` and borders `a=0`/`b=0`, keeps `te`).
        for (const SettledSurface &ss : ev_settled_surfaces) {
            if (!ss.exact_on || !ss.has_rhs_jump || !ss.flow_jumps_on_surface)
                continue;
            std::vector<double> gp(static_cast<std::size_t>(nc), 0.0);
            host.eval_root_gp(ss.surface, t_evt, x_after.data(), gp);
            if (static_cast<int>(gp.size()) < nc)
                gp.resize(static_cast<std::size_t>(nc), 0.0);
            for (int j = 0; j < nc; ++j) {
                if (in_vec(no_tau, j) || in_vec(at_a_tie, j))
                    continue;
                const double tau_ev = primary_ev_tau_col[static_cast<std::size_t>(j)];
                const double *sj = s_after.data() + static_cast<std::size_t>(j) * n;
                std::vector<double> Dj(static_cast<std::size_t>(n));
                for (int i = 0; i < n; ++i)
                    Dj[static_cast<std::size_t>(i)] =
                        sj[i] + f_after[static_cast<std::size_t>(i)] * tau_ev;
                const double c_term = gp[static_cast<std::size_t>(j)] + ss.gt * tau_ev;
                const crossing::Sum num = sparse_col_num(ss.sp, ss.gx, Dj.data(), c_term);
                if (num.terms > 0 && !crossing::zero_to_within_rounding(num))
                    add_unique(no_tau, j);
            }
            if (ss.parked) {
                std::vector<int> border_cols;
                host.eval_gdot_column_moves(ss.surface, t_evt, x_after.data(), s_after.data(),
                                            ss.sp, ss.gx, ss.gt, border_cols);
                for (int j : border_cols)
                    add_unique(no_tau, j);
            }
        }

        if (!at_a_tie.empty() || !no_tau.empty())
            host.refuse_columns(t_evt, at_a_tie, no_tau);

        // 9. G7 step 7: reschedule future with s⁺, sync roots, check flows, restart once.
        if (!moved_events.empty()) {
            HeldRescheduleResult rr = host.reschedule(t_evt, t_last, x_after.data(), s_after.data(),
                                                      moved_events, /*with_future=*/true);
            if (!rr.immediate_flips.empty()) {
                host.flip(rr.immediate_flips);
                replanned(t_evt, rr);
                bool dep_rhs = false;
                host.update_dependents(t_evt, x_after.data(), dep_rhs);
                integ.parameters_changed();
            }
            for (const HeldInstant &in : rr.instants)
                check_clocks(in, n);
            sched.replace_after(t_evt, std::move(rr), moved_events, plan, host);
        }
        host.sync_event_roots();

        if (steps_on && (any_rhs || root_ch || any_ev_fired)) {
            check_flows(t_evt, s_after.data(), has_lim ? &lim : nullptr);
            watch_columns_past_surfaces(integ, host, plan, t_evt, integ.state(), s_after.data(),
                                        settle_info.surfaces);
            restart = true;
        }
        // The columns reach the row only through a restart: one that jumped,
        // or a batch that fired, at the last output too (as apply_stop and
        // apply_rooted_columns_batch hand theirs over), or that row reports
        // the state after the batch beside the columns before it.
        if (!restart && (any_ev_fired || s_after != s_before))
            restart = true;
        if (restart) {
            integ.restart(t_evt, integ.state(), s_after.data());
            if (has_lim)
                integ.set_restart_limit(t_evt, integ.state(), lim.data());
        }

        // 10. Record recent batches for subsequent D15 / moved-fire checks.
        if (has_sched_flips) {
            last_sched_any.valid = true;
            last_sched_any.t = t_evt;
            last_sched_any.band = 0.0;
            last_sched_any.orig_flips = sched_orig;
            last_sched_any.new_flips = sched_new;
            last_sched_any.surfaces.clear();
        }
        if (has_sched_flips && sched_rhs) {
            last_sched.valid = true;
            last_sched.t = t_evt;
            last_sched.band = 0.0;
            last_sched.orig_flips = std::move(sched_orig);
            last_sched.new_flips = std::move(sched_new);
            last_sched.surfaces.clear();
        }
        if (has_real_sw_hit && root_rhs && !root_new_flips.empty()) {
            last_root.valid = true;
            last_root.t = t_evt;
            last_root.band = sw_band;
            last_root.orig_flips = std::move(root_orig_flips);
            last_root.new_flips = std::move(root_new_flips);
            last_root.surfaces = std::move(root_hit_surfaces);
        }
        if (any_ev_fired && !fire_records.empty()) {
            last_event.valid = true;
            last_event.t = t_evt;
            last_event.band = ev_band;
            last_event.x_before = x_before;
            last_event.x_after = x_after;
            last_event.tau = primary_ev_tau_col;
            last_event.fires = std::move(fires);
        }
    };

    // Unified G7 steps 1-7 plain batch for models with events (issue #2056).
    auto apply_plain_event_batch = [&](double t_evt, const Stop *sched_stop,
                                       const std::vector<RootHit> &all_hits, double root_tol) {
        const bool steps_on = t_evt < t_last;
        bool restart = (sched_stop != nullptr && sched_stop->pulse);
        bool any_rhs = false;
        bool root_ch = false;
        std::vector<double> lim;
        bool has_lim = false;

        std::vector<RootHit> switch_hits;
        std::vector<RootHit> event_hits;
        for (const RootHit &h : all_hits) {
            if (h.surface >= 0)
                switch_hits.push_back(h);
            if (h.event_idx >= 0)
                event_hits.push_back(h);
        }

        // G7 step 2: flip scheduled switch slots and settle located switch crossings.
        const bool flipped = sched_stop != nullptr && sched_stop->instant != nullptr &&
                             !sched_stop->instant->flips.empty();
        std::vector<double> u_arrived;
        if (flipped) {
            const std::vector<HeldFlip> &flips = sched_stop->instant->flips;
            if (has_roots)
                host.eval_roots(t_evt, integ.state(), u_arrived);
            host.check_departing_instant_refusals(t_evt, integ.state(), *sched_stop->instant);
            host.flip(flips);
            bool dep_rhs = false;
            host.update_dependents(t_evt, integ.state(), dep_rhs);
            integ.parameters_changed();
            const bool rhs = dep_rhs || std::any_of(flips.begin(), flips.end(),
                                                    [](const HeldFlip &fl) { return fl.in_rhs; });
            if (rhs) {
                any_rhs = true;
                if (!sched_stop->instant->clocks.empty()) {
                    integ.flows(t_evt, integ.state(), f.data());
                    if (!all_finite(f))
                        land_clocks(integ, host, *sched_stop->instant, t_evt, f);
                }
            }
        }
        // A flip only the outputs read still moves the rooted slots that read
        // it (`X > thr` beside `thr := piecewise(0.5, time >= 2, 5)`), as
        // apply_stop settles them after every flip.
        if (has_roots && (!switch_hits.empty() || flipped)) {
            if (!switch_hits.empty()) {
                host.check_departing_refusals(t_evt, integ.state(), switch_hits);
                if (sched_stop == nullptr)
                    host.check_rest(t_evt, t_prev_row, t_last, integ.state(), true);
            }
            bool rrhs = false;
            bool rch = false;
            settle_roots(integ, host, plan, t_evt, integ.state(), switch_hits, rrhs, rch, lim,
                         has_lim, /*allow_second_order_cascade=*/true, nullptr,
                         u_arrived.empty() ? nullptr : &u_arrived);
            any_rhs = any_rhs || rrhs;
            root_ch = root_ch || rch;
        }

        // G7 steps 3-5: fire events with step-4 re-reads after each immediate fire.
        const std::vector<HeldEventStop> empty_ev_stops;
        const std::vector<HeldEventStop> &sched_ev_stops =
            (sched_stop != nullptr && sched_stop->instant != nullptr)
                ? sched_stop->instant->event_stops
                : empty_ev_stops;
        std::vector<int> moved_events;
        auto on_after_fire = [&](int fired_ei) {
            if (host.event_moves_schedule(fired_ei)) {
                moved_events.push_back(fired_ei);
                HeldRescheduleResult rr = host.reschedule(t_evt, t_last, integ.state(), nullptr,
                                                          {fired_ei}, /*with_future=*/false);
                if (!rr.immediate_flips.empty()) {
                    host.flip(rr.immediate_flips);
                    replanned(t_evt, rr);
                    bool dep_rhs = false;
                    host.update_dependents(t_evt, integ.state(), dep_rhs);
                    integ.parameters_changed();
                    any_rhs = true;
                }
            }
            if (has_roots) {
                host.note_event_on_surface(t_evt, integ.state(), fired_ei);
                bool rrhs = false;
                bool rch = false;
                std::vector<double> rlim;
                bool has_rlim = false;
                settle_roots(integ, host, plan, t_evt, integ.state(), {}, rrhs, rch, rlim, has_rlim,
                             /*allow_second_order_cascade=*/true);
                any_rhs = any_rhs || rrhs;
                root_ch = root_ch || rch;
                if (has_rlim) {
                    lim = std::move(rlim);
                    has_lim = true;
                }
            }
        };
        std::vector<int> fired_events;
        bool any_ev_fired = fire_as_written(t_evt, sched_ev_stops, event_hits, {}, root_tol,
                                            /*on_crossing=*/true, on_after_fire, fired_events);

        // G7 step 7: reschedule moved future stops, sync event root directions,
        // and restart CVODES once if state, branches, or pulse changed.
        if (!moved_events.empty()) {
            HeldRescheduleResult rr = host.reschedule(t_evt, t_last, integ.state(), nullptr,
                                                      moved_events, /*with_future=*/true);
            if (!rr.immediate_flips.empty()) {
                host.flip(rr.immediate_flips);
                replanned(t_evt, rr);
                bool dep_rhs = false;
                host.update_dependents(t_evt, integ.state(), dep_rhs);
                integ.parameters_changed();
                any_rhs = true;
            }
            for (const HeldInstant &in : rr.instants)
                check_clocks(in, n);
            sched.replace_after(t_evt, std::move(rr), moved_events, plan, host);
        }
        host.sync_event_roots();

        if (steps_on && (any_rhs || root_ch || any_ev_fired)) {
            check_flows(t_evt, nullptr, has_lim ? &lim : nullptr);
            restart = true;
        }
        if (restart) {
            integ.restart(t_evt, integ.state(), nullptr);
            if (has_lim)
                integ.set_restart_limit(t_evt, integ.state(), lim.data());
        }
    };

    // Applies a unified batch (optional scheduled stop `s` + located root hits
    // `hits`) at `t_evt` when `has_roots && nc > 0` (contract G5, G7, D12, D15).
    auto apply_rooted_columns_batch = [&](double t_evt, const Stop *sched_stop,
                                          const std::vector<RootHit> &hits, double root_tol,
                                          const Stop *next_sched_stop) {
        const bool steps_on = t_evt < t_last;
        const bool has_sched = sched_stop != nullptr && sched_stop->instant != nullptr &&
                               !sched_stop->instant->flips.empty();
        bool restart = (sched_stop != nullptr && sched_stop->pulse);

        // 1. Capture pre-batch state: s⁻, f⁻ (with scale/terms), and old slot values.
        const std::vector<double> s_before(
            integ.sensitivities(),
            integ.sensitivities() + static_cast<std::size_t>(n) * static_cast<std::size_t>(nc));
        std::vector<double> f_before(static_cast<std::size_t>(n), 0.0);
        std::vector<double> f_before_scale(static_cast<std::size_t>(n), 0.0);
        std::vector<std::size_t> f_before_terms(static_cast<std::size_t>(n), 0);
        integ.flows_with_scale(t_evt, integ.state(), f_before.data(), f_before_scale.data(),
                               f_before_terms.data());

        // Check departing D8 refusals before flipping.
        if (has_sched)
            host.check_departing_instant_refusals(t_evt, integ.state(), *sched_stop->instant);
        std::vector<double> u_arrived;
        if (has_sched)
            host.eval_roots(t_evt, integ.state(), u_arrived);
        if (!hits.empty())
            host.check_departing_refusals(t_evt, integ.state(), hits);

        // 2. Compute τ for every located root hit (before any branch flips!).
        std::map<int, RootTauInfo> hit_taus;
        std::vector<int> extra_no_tau;
        std::vector<int> extra_at_a_tie;
        auto add_unique = [](std::vector<int> &v, int j) {
            if (std::find(v.begin(), v.end(), j) == v.end())
                v.push_back(j);
        };
        double max_sigma_t = 0.0;
        bool has_real_hit = false;
        for (const RootHit &h : hits) {
            if (h.surface < 0 || h.surface >= host.n_roots())
                continue;
            if (hit_taus.find(h.surface) != hit_taus.end())
                continue;
            RootTauInfo rti =
                compute_root_tau(integ, host, plan, h.surface, h.grazing_near_miss, t_evt, t_span,
                                 integ.state(), s_before, f_before, f_before_scale, f_before_terms);
            if (!h.grazing_near_miss) {
                has_real_hit = true;
                if (rti.reads_state && rti.sigma_t > max_sigma_t)
                    max_sigma_t = rti.sigma_t;
            }
            // Refuse grazing jump columns even if the state bounces off the
            // surface without flipping (e.g. `graze_exact`).
            if (rti.has_rhs_jump && rti.grazing) {
                for (int j = 0; j < nc; ++j) {
                    if (!std::isfinite(rti.tau[static_cast<std::size_t>(j)]))
                        add_unique(extra_no_tau, j);
                }
            }
            hit_taus.emplace(h.surface, std::move(rti));
        }
        if (!has_sched && !has_real_hit) {
            // Only grazing_near_miss hits arrived: refuse moving columns if any,
            // otherwise continue without flipping or restarting.
            if (!extra_no_tau.empty())
                host.refuse_columns(t_evt, {}, extra_no_tau);
            return;
        }
        if (!has_sched && has_real_hit)
            host.check_rest(t_evt, t_prev_row, t_last, integ.state(), true);

        // Snapshot scheduled flips' old values before flipping.
        std::vector<HeldFlip> sched_orig;
        std::vector<HeldFlip> sched_new;
        bool sched_rhs = false;
        if (has_sched) {
            for (const HeldFlip &fl : sched_stop->instant->flips) {
                HeldFlip of = fl;
                of.value = host.branch(fl.slot);
                sched_orig.push_back(std::move(of));
                sched_new.push_back(fl);
                if (fl.in_rhs)
                    sched_rhs = true;
            }
            host.flip(sched_stop->instant->flips);
            bool dep_rhs = false;
            if (host.update_dependents(t_evt, integ.state(), dep_rhs))
                sched_rhs = sched_rhs || dep_rhs;
            integ.parameters_changed();
        }

        // 3. Classify & flip rooted surfaces (allowing second-order parked
        //    cascades when a scheduled stop or primary root hit drove the batch).
        bool root_rhs = false;
        bool root_ch = false;
        std::vector<double> lim;
        bool has_lim = false;
        RootSettleInfo settle_info;
        const bool allow_cascade = has_sched || has_real_hit;
        settle_roots(integ, host, plan, t_evt, integ.state(), hits, root_rhs, root_ch, lim, has_lim,
                     allow_cascade, &settle_info, u_arrived.empty() ? nullptr : &u_arrived);

        // 4. Check coupled-SCC ties (G7/G9/D12, e.g. `joint_pair` and `coincident_state`):
        //    even if one surface of a coupled SCC stayed on its old branch in
        //    the joint G9 solution (`joint_pair` Row 1), separating their τ
        //    changes which crosses first and thus the trajectory.
        for (const SettledSurface &ss : settle_info.surfaces) {
            if (!ss.was_coupled || ss.scc_surfaces.empty())
                continue;
            auto it_a = hit_taus.find(ss.surface);
            if (it_a == hit_taus.end())
                continue;
            for (int peer : ss.scc_surfaces) {
                if (peer <= ss.surface)
                    continue;
                auto it_b = hit_taus.find(peer);
                if (it_b == hit_taus.end())
                    continue;
                if (!it_a->second.has_rhs_jump && !it_b->second.has_rhs_jump)
                    continue;
                for (int j = 0; j < nc; ++j) {
                    const double ta = it_a->second.tau[static_cast<std::size_t>(j)];
                    const double tb = it_b->second.tau[static_cast<std::size_t>(j)];
                    if (!std::isfinite(ta) || !std::isfinite(tb)) {
                        add_unique(extra_no_tau, j);
                    } else if (!taus_agree(ta, tb)) {
                        add_unique(extra_at_a_tie, j);
                    }
                }
            }
        }

        // Determine the driving crossing's τ for any cascaded flip (parked
        // cascade like `parked_on_surface` / `parked_zero_window`, or direct
        // off-surface update like `mod_state`'s inner comparison).
        const auto driving_tau_for_col = [&](int j, bool &ambiguous) {
            return tau_of_crossings(sched_new, hit_taus, j, ambiguous);
        };

        check_moved_surfaces(integ, host, plan, t_evt, t_span, integ.state(), settle_info, hit_taus,
                             s_before, f_before, f_before_scale, f_before_terms,
                             driving_tau_for_col, extra_at_a_tie);

        // Map surface -> SettledSurface for quick lookup of cascade status.
        std::map<int, const SettledSurface *> settled_by_surf;
        for (const SettledSurface &ss : settle_info.surfaces)
            settled_by_surf[ss.surface] = &ss;

        // 5. Build the unified batch flip list (scheduled + changed rooted flips).
        HeldInstant batch;
        batch.t = t_evt;
        std::vector<double> batch_old;
        if (has_sched) {
            for (std::size_t idx = 0; idx < sched_new.size(); ++idx) {
                batch.flips.push_back(sched_new[idx]);
                batch_old.push_back(sched_orig[idx].value);
            }
        }
        std::vector<HeldFlip> root_orig_flips;
        std::vector<HeldFlip> root_new_flips;
        std::vector<int> root_hit_surfaces;
        for (const auto &[surf, rti] : hit_taus) {
            if (!rti.grazing_near_miss)
                root_hit_surfaces.push_back(surf);
        }
        for (std::size_t idx = 0; idx < settle_info.changed_flips.size(); ++idx) {
            HeldFlip fl = settle_info.changed_flips[idx];
            const double ov = settle_info.changed_old[idx];
            const int surf = settle_info.changed_surface[idx];
            const bool is_jump_slot = slot_jumps(plan, surf, fl.slot);
            const auto s_it = settled_by_surf.find(surf);
            const bool is_cascade =
                (surf < 0) ||
                (s_it != settled_by_surf.end() && s_it->second->from_parked_cascade) ||
                (hit_taus.find(surf) == hit_taus.end());
            std::vector<double> flip_tau(static_cast<std::size_t>(nc), 0.0);
            if (is_cascade) {
                for (int j = 0; j < nc; ++j) {
                    bool amb = false;
                    const double dt = driving_tau_for_col(j, amb);
                    if (amb && fl.in_rhs && is_jump_slot)
                        add_unique(extra_at_a_tie, j);
                    flip_tau[static_cast<std::size_t>(j)] = dt;
                }
            } else {
                auto ht = hit_taus.find(surf);
                if (ht != hit_taus.end())
                    flip_tau = ht->second.tau;
            }
            if (fl.in_rhs) {
                fl.moves = flip_tau;
                if (is_jump_slot)
                    fl.tau = flip_tau;
                else
                    fl.tau.clear(); // Bend: s⁺ = s⁻ (G5)
            }
            HeldFlip of = fl;
            of.value = ov;
            root_orig_flips.push_back(std::move(of));
            root_new_flips.push_back(fl);
            batch.flips.push_back(std::move(fl));
            batch_old.push_back(ov);
        }

        // Check comoving-frame requirements on moving rooted jumps/bends.
        for (const HeldFlip &fl : root_new_flips) {
            if (fl.in_rhs && fl.moves.size() == static_cast<std::size_t>(nc))
                host.check_root_comoving(t_evt, fl.moves);
        }

        // 6. Same-instant one-way coupling & D15 near-tie checks.
        // 6a. Same-instant scheduled + rooted pair: catches one-way coupling
        //     where flipping the scheduled switch changes a state surface's ġ
        //     even when f(t, x) itself commutes across the 4 corners.
        if (has_sched && sched_rhs && has_real_hit && root_rhs && !root_new_flips.empty()) {
            check_d15_pair(integ, host, plan, t_evt, integ.state(), root_orig_flips, root_new_flips,
                           root_hit_surfaces, sched_orig, sched_new, {}, extra_at_a_tie);
        }
        // 6b. Same-instant distinct rooted surfaces (even in separate size-1
        //     Tarjan SCCs, i.e. one-way state-switch coupling).
        if (has_real_hit && root_rhs && root_hit_surfaces.size() >= 2) {
            std::map<int, std::pair<std::vector<HeldFlip>, std::vector<HeldFlip>>> by_surf;
            for (std::size_t idx = 0; idx < settle_info.changed_flips.size(); ++idx) {
                const int surf = settle_info.changed_surface[idx];
                if (surf < 0 || hit_taus.find(surf) == hit_taus.end())
                    continue;
                by_surf[surf].first.push_back(root_orig_flips[idx]);
                by_surf[surf].second.push_back(root_new_flips[idx]);
            }
            std::vector<int> surfs;
            for (const auto &kv : by_surf)
                surfs.push_back(kv.first);
            for (std::size_t a = 0; a < surfs.size(); ++a) {
                for (std::size_t b = a + 1; b < surfs.size(); ++b) {
                    const int ra = surfs[a];
                    const int rb = surfs[b];
                    check_d15_pair(integ, host, plan, t_evt, integ.state(), by_surf[ra].first,
                                   by_surf[ra].second, {ra}, by_surf[rb].first, by_surf[rb].second,
                                   {rb}, extra_at_a_tie);
                }
            }
        }
        // 6c. D15 near-tie checks against adjacent scheduled stops and recent
        //     different-surface root crossings (including root_on_t).
        const double root_band = std::max(root_tol, held::kHeldOrderBand * max_sigma_t);
        if (has_real_hit && root_rhs && !root_new_flips.empty()) {
            // Check against previous scheduled instant.
            if (last_sched.valid && t_evt > last_sched.t && t_evt - last_sched.t <= root_band) {
                check_d15_pair(integ, host, plan, t_evt, integ.state(), root_orig_flips,
                               root_new_flips, root_hit_surfaces, last_sched.orig_flips,
                               last_sched.new_flips, {}, extra_at_a_tie);
            }
            // Check against next scheduled instant ahead.
            if (next_sched_stop != nullptr && next_sched_stop->instant != nullptr &&
                !next_sched_stop->instant->flips.empty() && next_sched_stop->t > t_evt &&
                next_sched_stop->t - t_evt <= root_band) {
                std::vector<HeldFlip> ns_orig, ns_new;
                for (const HeldFlip &fl : next_sched_stop->instant->flips) {
                    HeldFlip of = fl;
                    of.value = host.branch(fl.slot);
                    ns_orig.push_back(std::move(of));
                    ns_new.push_back(fl);
                }
                check_d15_pair(integ, host, plan, t_evt, integ.state(), root_orig_flips,
                               root_new_flips, root_hit_surfaces, ns_orig, ns_new, {},
                               extra_at_a_tie);
            }
            // Check against previous different-surface root crossing.
            if (last_root.valid && t_evt > last_root.t &&
                t_evt - last_root.t <= std::max(root_band, last_root.band)) {
                bool same_surface = false;
                for (int r : root_hit_surfaces) {
                    if (std::find(last_root.surfaces.begin(), last_root.surfaces.end(), r) !=
                        last_root.surfaces.end()) {
                        same_surface = true;
                        break;
                    }
                }
                if (!same_surface) {
                    check_d15_pair(integ, host, plan, t_evt, integ.state(), root_orig_flips,
                                   root_new_flips, root_hit_surfaces, last_root.orig_flips,
                                   last_root.new_flips, last_root.surfaces, extra_at_a_tie);
                }
            }
        }
        // 6d. Scheduled stop arriving within a recent state crossing's D15 band
        //     (catches cases where an intervening non-RHS or smooth-pulse stop
        //     sat between the state crossing and this scheduled instant).
        if (has_sched && sched_rhs && last_root.valid && t_evt > last_root.t &&
            t_evt - last_root.t <= last_root.band) {
            check_d15_pair(integ, host, plan, t_evt, integ.state(), sched_orig, sched_new, {},
                           last_root.orig_flips, last_root.new_flips, last_root.surfaces,
                           extra_at_a_tie);
        }

        // 7. Compute f⁺ and jump the columns once for the whole batch (G5, G7).
        const bool any_rhs = sched_rhs || root_rhs;
        Jump jump(integ, host, batch);
        const bool jumps = jump.any() || !extra_at_a_tie.empty() || !extra_no_tau.empty();

        if (!batch.flips.empty() && jumps) {
            std::vector<HeldFlip> leaves = batch.flips;
            for (std::size_t idx = 0; idx < leaves.size(); ++idx)
                leaves[idx].value = batch_old[idx];
            host.require_finite_before(t_evt, integ.state(), f_before.data(), leaves);
            jump.seed(s_before, f_before, batch_old);
        }

        std::vector<double> s_after;
        if ((steps_on && (any_rhs || root_ch)) || jumps) {
            if (has_lim) {
                f = lim;
            } else {
                integ.flows(t_evt, integ.state(), f.data());
                if (has_sched && !all_finite(f))
                    land_clocks(integ, host, *sched_stop->instant, t_evt, f);
            }
            host.require_finite(t_evt, integ.state(), f.data(), nullptr);
            restart = true;
        } else if (has_sched && sched_rhs && !sched_stop->instant->clocks.empty()) {
            integ.flows(t_evt, integ.state(), f.data());
            if (!all_finite(f))
                land_clocks(integ, host, *sched_stop->instant, t_evt, f);
        }

        if (jumps) {
            if (batch.flips.empty()) {
                host.refuse_columns(t_evt, extra_at_a_tie, extra_no_tau);
            }
            s_after = jump.after(t_evt, integ.state(), f, extra_at_a_tie, extra_no_tau);
        }
        if (steps_on && (any_rhs || root_ch)) {
            const double *s_at = jumps ? s_after.data() : integ.sensitivities();
            check_flows(t_evt, s_at, has_lim ? &lim : nullptr);
            watch_columns_past_surfaces(integ, host, plan, t_evt, integ.state(), s_at,
                                        settle_info.surfaces);
        }
        if (restart) {
            if (s_after.empty())
                s_after = s_before;
            integ.restart(t_evt, integ.state(), s_after.data());
            if (has_lim)
                integ.set_restart_limit(t_evt, integ.state(), lim.data());
        }

        // 8. Record recent batches for subsequent D15 checks.
        if (has_sched && sched_rhs) {
            last_sched.valid = true;
            last_sched.t = t_evt;
            last_sched.band = 0.0;
            last_sched.orig_flips = std::move(sched_orig);
            last_sched.new_flips = std::move(sched_new);
            last_sched.surfaces.clear();
        }
        if (has_real_hit && root_rhs && !root_new_flips.empty()) {
            last_root.valid = true;
            last_root.t = t_evt;
            last_root.band = root_band;
            last_root.orig_flips = std::move(root_orig_flips);
            last_root.new_flips = std::move(root_new_flips);
            last_root.surfaces = std::move(root_hit_surfaces);
        }
    };

    // Applies scheduled stop `s` at `s.t`.
    auto apply_stop = [&](const Stop &s, const std::vector<RootHit> &extra_hits,
                          double root_tol = 0.0) {
        if (has_roots && nc > 0) {
            // The rooted path has consumed `s`, so peek() is the stop after it.
            apply_rooted_columns_batch(s.t, &s, extra_hits, root_tol, sched.peek());
            return;
        }
        const bool steps_on = s.t < t_last;
        bool restart = s.pulse;
        std::vector<double> s_after;
        std::vector<double> u_arrived;
        if (s.instant != nullptr && !s.instant->flips.empty()) {
            const std::vector<HeldFlip> &flips = s.instant->flips;
            if (has_roots)
                host.eval_roots(s.t, integ.state(), u_arrived);
            host.check_departing_instant_refusals(s.t, integ.state(), *s.instant);
            Jump jump(integ, host, *s.instant);
            const bool jumps = jump.any();
            if (jumps)
                jump.before(s.t, integ.state());
            host.flip(flips);
            bool dep_rhs = false;
            host.update_dependents(s.t, integ.state(), dep_rhs);
            integ.parameters_changed();
            const bool rhs = dep_rhs || std::any_of(flips.begin(), flips.end(),
                                                    [](const HeldFlip &fl) { return fl.in_rhs; });
            if ((steps_on && rhs) || jumps) {
                integ.flows(s.t, integ.state(), f.data());
                if (!all_finite(f))
                    land_clocks(integ, host, *s.instant, s.t, f);
                host.require_finite(s.t, integ.state(), f.data(), nullptr);
                restart = true;
            } else if (rhs && !s.instant->clocks.empty()) {
                integ.flows(s.t, integ.state(), f.data());
                if (!all_finite(f))
                    land_clocks(integ, host, *s.instant, s.t, f);
            }
            if (jumps)
                s_after = jump.after(s.t, integ.state(), f);
            if (steps_on && rhs && nc > 0)
                check_flows(s.t, jumps ? s_after.data() : integ.sensitivities());
        }
        std::vector<double> lim;
        bool has_lim = false;
        if (has_roots) {
            if (!extra_hits.empty())
                host.check_departing_refusals(s.t, integ.state(), extra_hits);
            bool root_rhs = false;
            bool root_ch = false;
            settle_roots(integ, host, plan, s.t, integ.state(), extra_hits, root_rhs, root_ch, lim,
                         has_lim, /*allow_second_order_cascade=*/true, nullptr,
                         u_arrived.empty() ? nullptr : &u_arrived);
            if (steps_on && (root_rhs || root_ch)) {
                check_flows(s.t,
                            nc > 0 ? (s_after.empty() ? integ.sensitivities() : s_after.data())
                                   : nullptr,
                            has_lim ? &lim : nullptr);
                restart = true;
            }
        }
        if (restart) {
            if (nc > 0 && s_after.empty())
                s_after.assign(integ.sensitivities(),
                               integ.sensitivities() + static_cast<std::size_t>(n) * nc);
            integ.restart(s.t, integ.state(), nc > 0 ? s_after.data() : nullptr);
            if (has_lim)
                integ.set_restart_limit(s.t, integ.state(), lim.data());
        }
    };

    for (int i = 1; i < n_out; ++i) {
        host.tick();
        const double tout = t_out[static_cast<std::size_t>(i)];

        if (!has_roots && !has_events) {
            // Fast path with no state/root_on_t roots and no events: identical to #2052/#2054.
            for (; sched.has_next() && sched.peek()->t <= tout; sched.advance()) {
                host.tick();
                const Stop &s = *sched.peek();
                took(s.instant);
                if (integ.too_close(s.t)) {
                    host.in_band(integ.time(), s.t, integ.state());
                } else {
                    integ.advance(s.t, s.t);
                }
                apply_stop(s, {});
            }
            if (tout == integ.time()) {
                // Already on tout.
            } else if (integ.too_close(tout)) {
                host.in_band(integ.time(), tout, integ.state());
            } else {
                const double stop = sched.next_time();
                integ.advance(tout, stop);
            }
            row(i, tout);
            continue;
        }

        // Rooted / event path: interleave scheduled stops, delayed events, and
        // located state/root_on_t/event crossings.
        while (true) {
            host.tick();
            const double pending_t = next_event_time();
            const double sched_t = sched.next_time();
            const double next_stop = std::min(sched_t, pending_t);
            const double target = std::min(tout, next_stop);

            auto consume_stop_at = [&](double t_hit, std::optional<HeldInstant> &in_copy,
                                       Stop &stop_copy) -> bool {
                if (!sched.has_next() || sched.peek()->t != t_hit)
                    return false;
                stop_copy = *sched.peek();
                took(stop_copy.instant);
                if (has_events && stop_copy.instant != nullptr) {
                    in_copy = *stop_copy.instant;
                    stop_copy.instant = &(*in_copy);
                }
                sched.advance();
                return true;
            };
            auto done_for_row = [&](double t_at) -> bool {
                if (t_at != tout)
                    return false;
                return sched.next_time() > tout && next_event_time() > tout;
            };

            if (integ.time() == target) {
                std::optional<HeldInstant> in_copy;
                Stop stop_copy{};
                const bool had_sched = consume_stop_at(target, in_copy, stop_copy);
                const bool had_pend = has_events && pending_t <= target;
                if (had_sched || had_pend) {
                    if (has_events) {
                        if (nc > 0)
                            apply_event_columns_batch(target, had_sched ? &stop_copy : nullptr, {},
                                                      0.0, sched.peek());
                        else
                            apply_plain_event_batch(target, had_sched ? &stop_copy : nullptr, {},
                                                    0.0);
                    } else {
                        apply_stop(stop_copy, {});
                    }
                    if (done_for_row(target))
                        break;
                    continue;
                }
                break;
            }
            if (integ.too_close(target)) {
                // What is read again just past an instant is read at the state there.
                if (target == tout || target != just_after(integ.time()))
                    host.in_band(integ.time(), target, integ.state());
                std::optional<HeldInstant> in_copy;
                Stop stop_copy{};
                const bool had_sched = consume_stop_at(target, in_copy, stop_copy);
                const bool had_pend = has_events && pending_t <= target;
                if (had_sched || had_pend) {
                    if (has_events) {
                        if (nc > 0)
                            apply_event_columns_batch(target, had_sched ? &stop_copy : nullptr, {},
                                                      0.0, sched.peek());
                        else
                            apply_plain_event_batch(target, had_sched ? &stop_copy : nullptr, {},
                                                    0.0);
                    } else {
                        apply_stop(stop_copy, {});
                    }
                    if (done_for_row(target))
                        break;
                    continue;
                }
                break;
            }

            const double t_before_adv = integ.time();
            const AdvanceResult adv = integ.advance(tout, next_stop);
            if (has_events)
                host.on_event_advance(t_before_adv, integ.time(), integ.state(),
                                      /*at_output=*/false);
            if (adv.outcome == AdvanceOutcome::Root) {
                const double t_root = integ.time();
                std::optional<HeldInstant> in_copy;
                Stop stop_copy{};
                const bool had_sched = consume_stop_at(t_root, in_copy, stop_copy);
                if (has_events) {
                    if (nc > 0)
                        apply_event_columns_batch(t_root, had_sched ? &stop_copy : nullptr,
                                                  adv.hits, adv.root_tol, sched.peek());
                    else
                        apply_plain_event_batch(t_root, had_sched ? &stop_copy : nullptr, adv.hits,
                                                adv.root_tol);
                    if (done_for_row(t_root))
                        break;
                    continue;
                }
                // If a scheduled stop shares this exact instant, apply them as one batch (G7).
                if (had_sched) {
                    apply_stop(stop_copy, adv.hits, adv.root_tol);
                    if (done_for_row(t_root))
                        break;
                    continue;
                }
                if (nc > 0) {
                    apply_rooted_columns_batch(t_root, nullptr, adv.hits, adv.root_tol,
                                               sched.peek());
                    if (done_for_row(t_root))
                        break;
                    continue;
                }
                const bool steps_on = t_root < t_last;
                // Contract D8: refuse if a departing branch is marked not finite
                // on the surface just reached.
                host.check_departing_refusals(t_root, integ.state(), adv.hits);
                // Check #1548 rest before flipping if a root landed at a receding/rest state.
                host.check_rest(t_root, t_prev_row, t_last, integ.state(), true);
                bool root_rhs = false;
                bool root_ch = false;
                std::vector<double> lim;
                bool has_lim = false;
                settle_roots(integ, host, plan, t_root, integ.state(), adv.hits, root_rhs, root_ch,
                             lim, has_lim, /*allow_second_order_cascade=*/true);
                if (steps_on && (root_rhs || root_ch)) {
                    check_flows(t_root, nullptr, has_lim ? &lim : nullptr);
                    integ.restart(t_root, integ.state(), nullptr);
                    if (has_lim)
                        integ.set_restart_limit(t_root, integ.state(), lim.data());
                }
                // When no branch changed (grazing touch or 1-ulp interpolant
                // bounce), the ODE did not change: do not restart CVODES, so it
                // continues smoothly past `t_root` without re-triggering.
                if (done_for_row(t_root))
                    break;
                continue;
            }

            // Reached `target` with no root.
            std::optional<HeldInstant> in_copy;
            Stop stop_copy{};
            const bool had_sched = consume_stop_at(target, in_copy, stop_copy);
            const bool had_pend = has_events && pending_t <= target;
            if (had_sched || had_pend) {
                if (has_events) {
                    if (nc > 0)
                        apply_event_columns_batch(target, had_sched ? &stop_copy : nullptr, {}, 0.0,
                                                  sched.peek());
                    else
                        apply_plain_event_batch(target, had_sched ? &stop_copy : nullptr, {}, 0.0);
                } else {
                    apply_stop(stop_copy, {});
                }
                if (done_for_row(target))
                    break;
                continue;
            }
            break;
        }

        if (has_events)
            host.on_event_advance(t_prev_row, tout, integ.state(), /*at_output=*/true);
        host.check_rest(tout, t_prev_row, t_last, integ.state(), false);
        t_prev_row = tout;
        row(i, tout);
    }
}

} // namespace bngsim::held
