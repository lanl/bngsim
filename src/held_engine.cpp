// bngsim/src/held_engine.cpp — the held engine's run loop (issue #2052)
//
// See held_engine.hpp. What it owes, by the contract's numbers
// (docs/development/integrator-contract.md):
//
// * G1: a branch holds between instants. The loop sets a slot only at an
//   instant of its plan.
// * G2: a time crossing is a stop hit exactly. The integrator never steps past
//   the next stop, and returns on it at the double the plan gives.
// * G4: the run restarts exactly at (t*, x(t*)), on the new branches, and the
//   restart takes its first step. It restarts at a smooth pulse's stop too,
//   where no branch flips, as today's engine does (#1286).
// * G6, D1 (a): a row asked at t reports the solution at t, and a row exactly
//   on an instant the side after it: the instants at or before a row are
//   applied before the row is recorded.
// * G7: the flips of one instant are one batch.
// * D2 (a): two instants a double apart are two instants, the second applied
//   with no step, so the solver's refusal of a step that short (CVODES'
//   CV_TOO_CLOSE) never reaches the caller. A row within the solver's roundoff
//   of the start or of a restart is owed the same way (#1646).
// * The comment from PR #2302 on #2052: a right-hand side that is not finite
//   on the branches just set is refused by name, never handed to the solver,
//   the columns' as well as the state's.
// * G5, with the columns: at an instant they jump by crossing::batch_jump,
//   s⁺ = s⁻ + (f⁻ − f⁺)·τ, reading the flows on either side and the plan's τ
//   alone. A column no flip moves (τ = 0) does not jump, nor at a bend,
//   except where the integrator carries the column across the bend in a
//   frame of its own: there the edge of a singular power is a double short of
//   where the run stops, and the column jumps by the bend's own flows at the
//   frame's rate (Jump::jump_tau). A row on the instant reports the jumped
//   columns (D1 (a)), the run's last row included.
// * D12, with the columns: where a column moves the members of a tie apart
//   (their τ differ in it), they do not cross together under it. They are
//   jumped one at a time, through the flows between them, in both orders a
//   column can move them in: the τ ascending (the parameter raised) and
//   descending (lowered). Where the two agree to within their rounding, the
//   tie has a derivative and the column takes it; where they differ, the
//   order decides the result and the column is refused, owed.

#include "held_engine.hpp"

#include "crossing_record.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace bngsim::held {

namespace {

// One place the run stops: an instant of the plan, a smooth-pulse stop, or
// both on one double.
struct Stop {
    double t;
    const HeldInstant *instant;
    bool pulse;
};

std::vector<Stop> stops_of(const HeldPlan &plan, double t_start) {
    std::vector<Stop> out;
    out.reserve(plan.instants.size() + plan.stops.size());
    double last = t_start;
    for (const HeldInstant &in : plan.instants) {
        if (!(in.t > last))
            throw std::invalid_argument(
                "run_held: the plan's instants must be after the start and ascending, got " +
                std::to_string(in.t) + " after " + std::to_string(last));
        out.push_back({in.t, &in, false});
        last = in.t;
    }
    std::vector<double> pulses(plan.stops);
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
// reads the flows again. A clock integrated a rounding error short of its
// crossing can leave a side undefined that is defined from the crossing on: a
// power of the clock's distance past it, k·((t − t*)/D)^0.2, is NaN a double
// before t*. The branch is held, so a clock a rounding error off changes no
// side, and is moved only where it leaves the flows undefined. Where they are
// still not finite, the run is refused as before: a clock's own flow is its
// constant rate, so the refusal names no clock.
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

// The columns' jump at one instant (G5, G7 step 6, D12). It reads the flows
// on either side, and on the branch sets between them for a tie a column
// moves apart, which it sets on the model and takes back.
class Jump {
  public:
    Jump(Integrator &integ, Host &host, const HeldInstant &in)
        : integ_(integ), host_(host), in_(in), n_(static_cast<std::size_t>(integ.size())),
          nc_(integ.columns()) {}

    // Whether any column jumps here: an in-RHS flip that a column moves.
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

    // The columns and the flows before the instant, with the slots it flips
    // as they stand: read before the flip. Flows that are not finite there
    // are refused by name (D8): a stop that rounds past the edge of a power's
    // domain reads the branch it leaves a double past that edge.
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

    // The columns just after the instant, from the flows after it on every
    // new branch (`f_after`, at the state `x`). Refuses the columns that have
    // no derivative here.
    std::vector<double> after(double t, const double *x, const std::vector<double> &f_after) {
        std::vector<double> s = s_before_;
        std::vector<int> at_a_tie;
        std::vector<int> no_tau;
        for (int j = 0; j < nc_; ++j) {
            // The in-RHS flips grouped by their τ in this column, ascending.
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
                continue; // s⁺ = s⁻: no flip here moves in this column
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
    // The τ flip `fl` jumps column `j` by: the plan's, and at a bend that the
    // integrator carries the column across in a frame of its own, the rate
    // the bend moves at in it. A frame carries a column across the edge of a
    // singular power and nothing else, and the run stops on the double t*,
    // which can fall short of that edge: the column still rises over the
    // sliver left, as (t_edge − t*)^(a−1), and the frame reads that rise as
    // (f⁻ − f⁺)·c over the bend's own flips, which is 0 in exact arithmetic.
    double jump_tau(const HeldFlip &fl, int j) const {
        const double tau = tau_of(fl, j);
        if (tau != 0.0)
            return tau;
        const double m = moves_of(fl, j);
        return m != 0.0 && std::isfinite(m) && integ_.frame_owns(j, m) ? m : 0.0;
    }

    // One column's jump over one group: s + (f_a − f_b)·τ.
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

    // The flows with the flips of `on` at their new values and the rest at
    // their old ones; false where they are not finite.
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
            integ_.parameters_changed();
            std::vector<double> got(n_, 0.0);
            integ_.flows(t, x, got.data());
            host_.flip(in_.flips);
            integ_.parameters_changed();
            hit = partial_.emplace(on, std::move(got)).first;
        }
        f = hit->second;
        return std::all_of(f.begin(), f.end(), [](double v) { return std::isfinite(v); });
    }

    // A tie the column moves apart, its groups in τ order: jumped one group at
    // a time in both orders. True, with the ascending order's columns in
    // `got`, where the two agree to within their rounding.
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

} // namespace

void run(Integrator &integ, Host &host, const HeldPlan &plan, const std::vector<double> &t_out) {
    if (t_out.empty())
        return;
    const double t0 = t_out.front();
    const std::vector<Stop> stops = stops_of(plan, t0);
    const int n = integ.size();
    const int nc = integ.columns();
    for (const HeldInstant &in : plan.instants)
        check_clocks(in, n);
    std::vector<double> f(static_cast<std::size_t>(n));
    std::vector<double> fs(static_cast<std::size_t>(n) * static_cast<std::size_t>(nc));

    // The right-hand side on branches just set, the columns' with it where
    // the integrator gives theirs, checked before the integrator is handed
    // them (D8).
    auto check_flows = [&](double t, const double *s) {
        const bool cols = integ.flows(t, integ.state(), f.data(), nc > 0 ? s : nullptr,
                                      nc > 0 ? fs.data() : nullptr) &&
                          nc > 0;
        host.require_finite(t, integ.state(), f.data(), cols ? fs.data() : nullptr);
    };

    // The branches the run starts on are the side after the start (D1 (a));
    // a model with none is today's, whose start the solver reads first.
    if (!plan.branches.empty())
        check_flows(t0, integ.sensitivities());
    host.row(0, t0, integ.state(), integ.sensitivities());

    // An instant on the run's last row sets the row's branches (D1 (a)), and
    // nothing is integrated after it: its flows are not handed to the
    // integrator, so they are neither checked (D8) nor restarted from, unless
    // a column jumps there, whose jump reads them. A model written only up to
    // the run's end (an SBML piecewise with no otherwise, BIOMD0000000527)
    // runs to that end, as on today's engine. A clock it lists is still moved
    // onto it where the flows there are not finite (land_clocks), so the row
    // is recorded on the side the instant set, with no refusal.
    const double t_last = t_out.back();
    std::size_t k = 0;
    const int n_out = static_cast<int>(t_out.size());
    for (int i = 1; i < n_out; ++i) {
        host.tick();
        const double tout = t_out[static_cast<std::size_t>(i)];
        // Every instant at or before the row, in time order, each as one
        // batch (G7), before the row is recorded (D1 (a)).
        for (; k < stops.size() && stops[k].t <= tout; ++k) {
            host.tick();
            const Stop &s = stops[k];
            if (integ.too_close(s.t)) {
                // D2 (a): a double, or a few, after a restart, which the
                // solver will not step over. The state is where it stands.
                host.in_band(integ.time(), s.t, integ.state());
            } else {
                integ.advance(s.t, s.t);
            }
            // A smooth pulse's stop restarts the run, as today's engine does
            // (#1286): the fall after the peak is taken from a first step.
            const bool steps_on = s.t < t_last;
            bool restart = s.pulse;
            std::vector<double> s_after;
            if (s.instant != nullptr && !s.instant->flips.empty()) {
                const std::vector<HeldFlip> &flips = s.instant->flips;
                Jump jump(integ, host, *s.instant);
                const bool jumps = jump.any();
                if (jumps)
                    jump.before(s.t, integ.state());
                host.flip(flips);
                integ.parameters_changed();
                const bool rhs = std::any_of(flips.begin(), flips.end(),
                                             [](const HeldFlip &fl) { return fl.in_rhs; });
                if ((steps_on && rhs) || jumps) {
                    integ.flows(s.t, integ.state(), f.data());
                    if (!all_finite(f))
                        land_clocks(integ, host, *s.instant, s.t, f);
                    host.require_finite(s.t, integ.state(), f.data(), nullptr);
                    restart = true;
                } else if (rhs && !s.instant->clocks.empty()) {
                    // The last row's instant: its flows are read only to move
                    // a clock integrated a rounding error short of it, which
                    // would leave the row's rates undefined (D7).
                    integ.flows(s.t, integ.state(), f.data());
                    if (!all_finite(f))
                        land_clocks(integ, host, *s.instant, s.t, f);
                }
                if (jumps)
                    s_after = jump.after(s.t, integ.state(), f);
                if (steps_on && rhs && nc > 0)
                    check_flows(s.t, jumps ? s_after.data() : integ.sensitivities());
            }
            if (restart) {
                if (nc > 0 && s_after.empty())
                    s_after.assign(integ.sensitivities(),
                                   integ.sensitivities() + static_cast<std::size_t>(n) * nc);
                integ.restart(s.t, integ.state(), nc > 0 ? s_after.data() : nullptr);
            }
        }
        if (tout == integ.time()) {
            // A row on the time the run stands at: a restart's row (D1 (a)),
            // or a row asked again.
        } else if (integ.too_close(tout)) {
            host.in_band(integ.time(), tout, integ.state());
        } else {
            const double stop =
                k < stops.size() ? stops[k].t : std::numeric_limits<double>::infinity();
            integ.advance(tout, stop);
        }
        host.row(i, tout, integ.state(), integ.sensitivities());
    }
}

} // namespace bngsim::held
