// The side a switch on its surface goes to. See held_classify.hpp.

#include "held_classify.hpp"
#include "held_first_flows.hpp"

#include "crossing_record.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace bngsim::held {

using crossing::sign_beyond_rounding;
using crossing::sparse_dot_plus_scaled;

namespace {

using Group = std::vector<std::size_t>; // of indices into the tasks

// The rates on one side of a surface, and the speed they give its residual.
struct Flow {
    explicit Flow(int n)
        : f(static_cast<std::size_t>(n)), scale(static_cast<std::size_t>(n)),
          terms(static_cast<std::size_t>(n)) {}

    bool finite() const {
        return std::isfinite(speed.value) && std::isfinite(speed.scale) && all_finite(f);
    }

    std::vector<double> f;
    std::vector<double> scale;
    std::vector<std::size_t> terms;
    crossing::Sum speed;
    bool limited = false; // some of `f` are one-sided limits
};

// Reads `flow` on the branches now set, at (t, x). When the state sits exactly
// on the surface `at`, whose residual has a gradient there, checks
// for a removable/one-sided jump on side `side` (+1 or -1) such as
// `atan(1/X)` at `X = 0` on `X < 0` (PR #2302 review, #2055): if f at `x`
// disagrees with the converging limit along `side * gx / |gx|^2` (or is
// non-finite while the limit converges cleanly), replaces those entries with
// the one-sided limit and sets `flow.limited`.
void read_on_side(Integrator &integ, double t, const double *x, const SettledSurface &at, int side,
                  Flow &flow) {
    integ.flows_with_scale(t, x, flow.f.data(), flow.scale.data(), flow.terms.data());
    if (!at.exact_on || side == 0 || at.sp.empty())
        return;
    double norm2 = 0.0;
    double x_scale = 1.0;
    for (std::size_t i = 0; i < at.sp.size(); ++i) {
        norm2 += at.gx[i] * at.gx[i];
        x_scale = std::max(x_scale, std::fabs(x[at.sp[i]]));
    }
    if (!(norm2 > 0.0) || !std::isfinite(norm2))
        return;
    const std::size_t n = flow.f.size();
    const double norm = std::sqrt(norm2);
    const double delta = std::ldexp(1.0, -40) * x_scale;
    const auto eval_at = [&](double mult, std::vector<double> &out) {
        std::vector<double> xp(x, x + n);
        const double step = static_cast<double>(side) * mult * delta / norm;
        for (std::size_t i = 0; i < at.sp.size(); ++i)
            xp[static_cast<std::size_t>(at.sp[i])] += step * at.gx[i];
        out.assign(n, 0.0);
        integ.flows(t, xp.data(), out.data());
    };
    std::vector<double> fh, f1, f2;
    eval_at(0.5, fh);
    eval_at(1.0, f1);
    eval_at(2.0, f2);
    const double eps = std::numeric_limits<double>::epsilon();
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(fh[i]) || !std::isfinite(f1[i]) || !std::isfinite(f2[i]))
            continue;
        const double mag = std::max(std::fabs(f1[i]), 1.0);
        const double d_lo = std::fabs(f1[i] - fh[i]);
        const double d_hi = std::fabs(f2[i] - f1[i]);
        // Must be converging to a finite limit as step halves (rules out log(x), 1/x).
        // When flow.f[i] is non-finite on the surface, require tight rounding-level
        // convergence (64*eps*mag) so scaled logarithmic poles like 1e5 + 1e-7*log(x)
        // never bypass D8's solver.branch_not_finite refusal.
        const double conv_floor = (!std::isfinite(flow.f[i]) ? 64.0 * eps : 1e-12) * mag;
        if (!(d_lo <= 1e-4 * mag && d_lo <= 0.75 * d_hi + conv_floor))
            continue;
        const double limit = 2.0 * fh[i] - f1[i];
        const double tol = 100.0 * std::max(d_hi, 1e-12 * mag);
        if (!std::isfinite(flow.f[i]) || std::fabs(flow.f[i] - limit) > tol) {
            flow.f[i] = limit;
            flow.scale[i] = std::max(flow.scale[i], std::fabs(limit));
            if (flow.terms[i] == 0 && limit != 0.0)
                flow.terms[i] = 1;
            flow.limited = true;
        }
    }
}

// Whether two flows differ beyond rounding in any species.
bool differ(const Flow &a, const Flow &b) {
    for (std::size_t i = 0; i < a.f.size(); ++i) {
        if (!std::isfinite(a.f[i]) || !std::isfinite(b.f[i]))
            return true;
        crossing::Sum d;
        d.value = a.f[i] - b.f[i];
        d.scale = std::fabs(a.f[i]) + std::fabs(b.f[i]);
        d.terms = (a.f[i] != 0.0 ? 1 : 0) + (b.f[i] != 0.0 ? 1 : 0);
        if (!crossing::zero_to_within_rounding(d))
            return true;
    }
    return false;
}

// Which way the residual of `b` goes where that of `a` rises, 1 or -1, for two surfaces through the
// state that lie along each other there: 0 where they do not. Both read the same species.
int way_along(const SettledSurface &a, const SettledSurface &b) {
    const std::size_t n = a.gx.size();
    const auto part = [n](const SettledSurface &s, std::size_t i) {
        return i < n ? s.gx[i] : s.gt;
    };
    std::size_t most = 0;
    for (std::size_t i = 1; i < n; ++i)
        if (std::fabs(a.gx[i]) > std::fabs(a.gx[most]))
            most = i;
    const double ratio = b.gx[most] / a.gx[most];
    if (!std::isfinite(ratio) || ratio == 0.0)
        return 0;
    for (std::size_t i = 0; i <= n; ++i) {
        const double along = ratio * part(a, i);
        if (!(std::fabs(part(b, i) - along) <= 1e-12 * (std::fabs(along) + std::fabs(part(b, i)))))
            return 0;
    }
    return ratio > 0.0 ? 1 : -1;
}

bool intersects(const std::unordered_set<int> &u, const std::unordered_set<int> &v) {
    const bool u_is_larger = u.size() > v.size();
    const std::unordered_set<int> &small = u_is_larger ? v : u;
    const std::unordered_set<int> &large = u_is_larger ? u : v;
    return std::any_of(small.begin(), small.end(), [&](int e) { return large.count(e) > 0; });
}

// Tarjan's strongly connected components of the graph whose edges are `dep_on`, each after the
// ones it depends on.
class Components {
  public:
    explicit Components(const std::vector<Group> &dep_on)
        : dep_on_(dep_on), found_at_(dep_on.size(), -1), low_(dep_on.size(), 0),
          on_stack_(dep_on.size(), false) {}

    std::vector<Group> in_order() {
        for (std::size_t i = 0; i < dep_on_.size(); ++i)
            if (found_at_[i] < 0)
                visit(i);
        return std::move(groups_);
    }

  private:
    void visit(std::size_t u) {
        found_at_[u] = low_[u] = timer_++;
        stack_.push_back(u);
        on_stack_[u] = true;
        for (const std::size_t v : dep_on_[u]) {
            if (found_at_[v] < 0) {
                visit(v);
                low_[u] = std::min(low_[u], low_[v]);
            } else if (on_stack_[v]) {
                low_[u] = std::min(low_[u], found_at_[v]);
            }
        }
        if (low_[u] != found_at_[u])
            return;
        Group group;
        while (group.empty() || group.back() != u) {
            group.push_back(stack_.back());
            on_stack_[stack_.back()] = false;
            stack_.pop_back();
        }
        std::sort(group.begin(), group.end());
        groups_.push_back(std::move(group));
    }

    const std::vector<Group> &dep_on_;
    std::vector<int> found_at_;
    std::vector<int> low_;
    std::vector<bool> on_stack_;
    Group stack_;
    int timer_ = 0;
    std::vector<Group> groups_;
};

// Runs the classification of one set of surfaces.
class Classifier {
  public:
    Classifier(Integrator &integ, Host &host, const HeldPlan &plan, double t, const double *x,
               const std::vector<SurfaceTask> &tasks, bool second_order)
        : integ_(integ), host_(host), plan_(plan), t_(t), x_(x), n_(integ.size()),
          second_order_(second_order), slides_(host.slides()), at_(tasks.size()),
          out_(tasks.size()) {
        for (std::size_t k = 0; k < tasks.size(); ++k)
            read_surface(tasks[k], at_[k], out_[k]);
    }

    SettledBranches classify() {
        remember_slots();
        for (const std::size_t k : put_bends_of_one_surface_together())
            stand_on(k, at_[k].written_side);
        leave_slides();
        for (const Group &group : groups_in_order()) {
            if (group.size() == 1)
                settle_one(group[0]);
            else
                settle_together(group);
        }
        note_what_changed();
        read_limit_again();
        return std::move(changed_);
    }

    std::vector<SettledSurface> &settled() { return out_; }

  private:
    // A surface to classify: what its slots hold on each side, and the side they hold on it.
    struct Surface {
        const HeldRoot *root = nullptr;
        double boundary = 0.0;
        int parked_exit_side = 0;
        int slide_exit_side = 0;
        bool slid = false; // the run slid along it until now
        std::vector<double> below;
        std::vector<double> on;
        std::vector<double> above;
        bool two_sided = true; // its slots on the surface are those of one of its sides
        int written_side = -1; // which one, where two-sided

        double value(int side, std::size_t slot) const {
            return side < 0 ? below[slot] : (side > 0 ? above[slot] : on[slot]);
        }

        // The side whose values the slots that `are_those` picks hold on the surface: 0 where they
        // are not those of one side.
        template <class Pick> int side_of_those(Pick are_those) const {
            bool as_below = true;
            bool as_above = true;
            for (std::size_t j = 0; j < on.size(); ++j) {
                if (!are_those(root->slots[j]))
                    continue;
                as_below = as_below && on[j] == below[j];
                as_above = as_above && on[j] == above[j];
            }
            return as_above ? +1 : (as_below ? -1 : 0);
        }

        void find_written_side() {
            written_side = side_of_those([](const HeldRootSlot &) { return true; });
            two_sided = written_side != 0;
        }
    };

    // Whether a choice of sides for a group agrees with the flow it gives.
    enum class Agrees { Yes, No, NotFinite };

    struct Sides {
        std::vector<int> side;
        std::vector<int> motion; // the sign of each residual's speed there, where read
    };

    void read_surface(const SurfaceTask &task, Surface &s, SettledSurface &out) {
        s.root = &plan_.roots[static_cast<std::size_t>(task.surface)];
        s.boundary = task.boundary;
        s.parked_exit_side = task.parked_exit_side;
        s.slide_exit_side = task.slide_exit_side;
        const std::size_t n_slots = s.root->slots.size();
        s.below.resize(n_slots);
        s.on.resize(n_slots);
        s.above.resize(n_slots);
        for (std::size_t j = 0; j < n_slots; ++j) {
            const double scale = host_.eval_roundn_scale(task.surface, static_cast<int>(j), t_, x_);
            slot_values_at_boundary(s.root->slots[j], task.boundary, scale, s.below[j], s.on[j],
                                    s.above[j]);
        }
        put_bends_together(s);
        s.find_written_side();
        out.surface = task.surface;
        out.exact_on = task.exact_on;
        out.from_hit = task.from_hit;
        host_.eval_root_grad(task.surface, t_, x_, out.sp, out.gx, out.gt);
    }

    // The rates on both sides of a bend meet on its surface, and only their slopes tell the sides
    // apart. So a bend has no value of its own there, whatever its condition gives: it takes the
    // side that the jumps of the surface are on, and all its bends take one. As written, `if(a > b,
    // a - b, 0)` and `if(a < b, b - a, 0)` are both off at a = b, and `max(a - b, 0)` and
    // `max(b - a, 0)` both on, a place the state can not be, whose slopes give wrong columns
    // (#2059).
    static void put_bends_together(Surface &s) {
        const int bends = s.side_of_those([](const HeldRootSlot &sl) { return !sl.is_jump; });
        int side = bends != 0 ? bends : 1;
        if (s.root->has_jump) {
            const int jumps = s.side_of_those([](const HeldRootSlot &sl) { return sl.is_jump; });
            side = jumps != 0 ? jumps : side;
        }
        for (std::size_t j = 0; j < s.on.size(); ++j)
            if (!s.root->slots[j].is_jump)
                s.on[j] = side < 0 ? s.below[j] : s.above[j];
    }

    // The same for bends whose surface is written in more than one way, as `max(k*(a - b), 0)` and
    // `max(k*(b - a), 0)`: each surface with no jump takes the side of the first that lies along
    // it, one with a jump before one with none. Returns those put on another side.
    Group put_bends_of_one_surface_together() {
        std::map<std::vector<int>, Group> by_species;
        for (const bool jumps : {true, false})
            for (std::size_t k = 0; k < at_.size(); ++k)
                if (at_[k].two_sided && at_[k].root->has_jump == jumps && !out_[k].sp.empty())
                    by_species[out_[k].sp].push_back(k);
        Group moved;
        for (const auto &[species, group] : by_species) {
            for (std::size_t p = 1; p < group.size(); ++p) {
                Surface &s = at_[group[p]];
                if (s.root->has_jump)
                    continue;
                int way = 0;
                std::size_t first = 0;
                while (first < p && (way = way_along(out_[group[first]], out_[group[p]])) == 0)
                    ++first;
                if (way == 0 || s.written_side == way * at_[group[first]].written_side)
                    continue;
                s.written_side = -s.written_side;
                s.on = s.written_side < 0 ? s.below : s.above;
                moved.push_back(group[p]);
            }
        }
        return moved;
    }

    // Every slide is found again, or not, on the flows as they are now. The state leaves one that
    // has ended on the side whose flow stopped pointing into its surface, which reads as standing
    // still there.
    void leave_slides() {
        if (slides_ == nullptr || !slides_->any())
            return;
        for (std::size_t k = 0; k < at_.size(); ++k)
            at_[k].slid = slides_->on(out_[k].surface);
        for (std::size_t k = 0; k < at_.size(); ++k) {
            if (at_[k].slid)
                slides_->end(out_[k].surface);
            if (at_[k].slide_exit_side == 0)
                continue;
            out_[k].chosen_side = at_[k].slide_exit_side;
            stand_on(k, out_[k].chosen_side);
        }
        integ_.parameters_changed();
    }

    // The surfaces in groups to classify one after another. One whose residual reads a species
    // that another's branch drives comes after it, so a one-way cascade (`parked_zero_window`,
    // where `q - A` feeds `B`'s rate law and `B = 0` feeds only `Y`) is classified step by step;
    // surfaces that drive each other (`joint_pair`, `joint_corner`) are one group (D16). A bend
    // drives none: the rates are the same on both its sides, however many bends the state stands
    // on, as in a row of compartments that are filled alike.
    std::vector<Group> groups_in_order() const {
        const std::size_t m = at_.size();
        std::vector<Group> dep_on(m);
        const auto settled = [&](std::size_t k) { return at_[k].slide_exit_side != 0; };
        if (m > 1) {
            std::vector<std::unordered_set<int>> reads(m);
            std::vector<std::unordered_set<int>> drives(m);
            for (std::size_t a = 0; a < m; ++a) {
                reads[a].insert(out_[a].sp.begin(), out_[a].sp.end());
                for (const HeldRootSlot &sl : at_[a].root->slots)
                    if (sl.is_jump)
                        drives[a].insert(sl.affects.begin(), sl.affects.end());
            }
            for (std::size_t a = 0; a < m; ++a)
                for (std::size_t b = 0; b < m; ++b)
                    if (a != b && !settled(a) && !settled(b) && intersects(reads[a], drives[b]))
                        dep_on[a].push_back(b);
        }
        std::vector<Group> groups = Components(dep_on).in_order();
        groups.erase(std::remove_if(groups.begin(), groups.end(),
                                    [&](const Group &group) { return settled(group[0]); }),
                     groups.end());
        return groups;
    }

    void settle_one(std::size_t k) {
        if (slides_ != nullptr && slides_->on(out_[k].surface)) // with one settled before it
            out_[k].chosen_side = at_[k].written_side;
        else if (at_[k].two_sided)
            settle_two_sided(k);
        else
            settle_three_sided(k);
        stand_on(k, out_[k].chosen_side);
    }

    // The run slides along surface `k` from here on. Its slots hold what the condition as written
    // gives on it (D13).
    void slide_along(std::size_t k) {
        if (!begin_slide(k))
            host_.refuse_slide(t_, slots_of({k}));
        out_[k].chosen_side = at_[k].written_side;
    }

    bool begin_slide(std::size_t k) {
        std::vector<HeldFlip> as_written;
        if (slides_ == nullptr ||
            !slides_->begin(t_, x_, out_[k].surface, at_[k].boundary, as_written))
            return false;
        set_slots(as_written);
        return true;
    }

    void settle_two_sided(std::size_t k) {
        const Surface &s = at_[k];
        SettledSurface &out = out_[k];
        const int written = s.written_side;
        const int other = -written;
        const Flow on_written = flow_on(k, written);
        const Flow on_other = flow_on(k, other);
        if (!on_written.finite()) {
            // Left as written, for check_flows to refuse the branch as not finite (D8): NaN is
            // no slide.
            out.chosen_side = written;
            return;
        }
        if (!on_other.finite()) {
            const bool leaves = written * sign_beyond_rounding(on_written.speed) < 0;
            out.chosen_side = leaves ? other : written;
            if (!leaves)
                keep_limit(k, on_written);
            return;
        }
        out.flow_jumps_on_surface = differ(on_written, on_other);
        crossing::OnSurface on;
        on.written = written;
        on.other = other;
        on.written_side = written;
        on.written_speed = on_written.speed;
        on.other_speed = on_other.speed;
        const crossing::Side found = crossing::side_on_surface(on);
        if (found.motion == crossing::Motion::Slides) {
            if (on_written.limited || on_other.limited) // not to be read on the surface
                host_.refuse_slide(t_, slots_of({k}));
            slide_along(k);
            return;
        }
        out.chosen_side = found.branch;
        out.parked = found.motion == crossing::Motion::Parks;
        out.more_than_one_solution = found.more_than_one_solution;
        const auto chosen = [&]() -> const Flow & {
            return out.chosen_side == written ? on_written : on_other;
        };
        if (out.parked && out.from_hit)
            stop_the_emptied(k, chosen(), out.chosen_side == written ? on_other : on_written);
        if (out.parked && s.parked_exit_side != 0) {
            // Both speeds still read 0 where it left: it goes to the side it left for.
            out.chosen_side = s.parked_exit_side;
            out.parked = false;
        } else if (second_order_ && !out.from_hit) {
            if (!out.parked) {
                out.from_parked_cascade = out.exact_on;
            } else {
                if (out.chosen_side != other)
                    stand_on(k, out.chosen_side); // reading the other side left it there
                const int later = side_a_little_later(k, chosen());
                if (later != 0 && later != out.chosen_side) {
                    out.chosen_side = later;
                    out.parked = false;
                    out.from_parked_cascade = true;
                }
            }
        }
        if (!out.parked)
            keep_limit(k, chosen());
    }

    // The side the state goes on to from surface `k`, which it has come to, where the flows on both
    // sides of it take it one way; 0 where they do not. `piecewise(0, I == 4, b*I)` is 0 for the
    // one instant at which I is 4, and I passes it. But `piecewise(0, X == 0, -k)` is written for
    // X to stop there, so a state that would take an empty species below 0 stays, with X at 0.
    int way_through(std::size_t k) {
        const Flow above = flow_on(k, +1);
        const Flow below = flow_on(k, -1);
        const int way = above.finite() ? sign_beyond_rounding(above.speed) : 0;
        if (way == 0 || !below.finite() || sign_beyond_rounding(below.speed) != way)
            return 0;
        const std::vector<int> emptied = emptied_on(k, way > 0 ? above : below);
        if (emptied.empty())
            return way;
        put_at_0(emptied);
        return 0;
    }

    // The species that emptied as the state came to surface `k`, where `on` is its flow there. The
    // crossing was found to within a little of where it is, in time, and X is off 0 by what it
    // moves in that: in `X*Y == 0` it is the one that empties, and not the other. Where a guard of
    // its own has stopped X, `X*Y` is off 0 by more than the flow makes up in so short a time.
    std::vector<int> emptied_on(std::size_t k, const Flow &on) {
        const SettledSurface &out = out_[k];
        const double off = std::fabs(host_.eval_root(out.surface, t_, x_) - at_[k].boundary);
        const double late = 2.0 * off / std::fabs(on.speed.value);
        const double found_within =
            4.0 * kHeldRootTolUlps * std::numeric_limits<double>::epsilon() * std::fabs(t_);
        std::vector<int> emptied;
        if (late > found_within)
            for (std::size_t i = 0; i < out.sp.size(); ++i)
                if (on.f[static_cast<std::size_t>(out.sp[i])] == 0.0 && stopped_at_0(k, i, off))
                    emptied.push_back(out.sp[i]);
        if (!emptied.empty())
            return emptied;
        for (const int j : out.sp) {
            const double f = on.f[static_cast<std::size_t>(j)];
            if (f < 0.0 && host_.stays_at_0(j) && std::fabs(x_[j]) <= -f * late)
                emptied.push_back(j);
        }
        return emptied;
    }

    // Puts at 0 what emptied on the flow `came` of one side of surface `k`, and stands still on
    // `now`: X, under `piecewise(k, X > 0, 0)`.
    void stop_the_emptied(std::size_t k, const Flow &now, const Flow &came) {
        if (!came.finite() || sign_beyond_rounding(came.speed) == 0)
            return;
        std::vector<int> emptied = emptied_on(k, came);
        emptied.erase(
            std::remove_if(emptied.begin(), emptied.end(),
                           [&](int j) { return now.f[static_cast<std::size_t>(j)] != 0.0; }),
            emptied.end());
        if (!emptied.empty())
            put_at_0(emptied);
    }

    // Whether the `i`-th species that surface `k` reads, which stands still, is 0 to within the
    // errors of the run, and the state on the surface where it is 0.
    bool stopped_at_0(std::size_t k, std::size_t i, double off) {
        const SettledSurface &out = out_[k];
        const int j = out.sp[i];
        if (!host_.stays_at_0(j) ||
            !(off <= host_.root_tolerance(out.surface, x_, {j}, {out.gx[i]})))
            return false;
        std::vector<double> x(x_, x_ + n_);
        x[static_cast<std::size_t>(j)] = 0.0;
        return host_.eval_root(out.surface, t_, x.data()) == at_[k].boundary;
    }

    // Goes on with `emptied` at 0, for this surface and those that come after it.
    void put_at_0(const std::vector<int> &emptied) {
        if (x_emptied_.empty())
            x_emptied_.assign(x_, x_ + n_);
        for (const int j : emptied)
            x_emptied_[static_cast<std::size_t>(j)] = 0.0;
        x_ = x_emptied_.data();
        changed_.emptied.insert(changed_.emptied.end(), emptied.begin(), emptied.end());
        for (SettledSurface &out : out_)
            host_.eval_root_grad(out.surface, t_, x_, out.sp, out.gx, out.gt);
    }

    // Whether a species that surface `k` reads stands still on it, a rounding off 0 or anywhere.
    bool one_stands_still(std::size_t k, const Flow &on_it) const {
        const std::vector<int> &sp = out_[k].sp;
        return std::any_of(sp.begin(), sp.end(), [&](int j) {
            return on_it.f[static_cast<std::size_t>(j)] == 0.0 && host_.stays_at_0(j);
        });
    }

    // A surface whose slots hold a value of their own on it: `==`, `!=`, `sgn`, or `>` and `>=`
    // of one residual.
    void settle_three_sided(std::size_t k) {
        SettledSurface &out = out_[k];
        Flow on_it = flow_on(k, 0);
        if (!on_it.finite())
            return; // on side 0, for check_flows to refuse (D8)
        int way = at_[k].parked_exit_side;
        if (way == 0 && out.from_hit &&
            (sign_beyond_rounding(on_it.speed) == 0 || one_stands_still(k, on_it))) {
            way = way_through(k);
            on_it = flow_on(k, 0); // with a species that has emptied at 0
        }
        const int motion = sign_beyond_rounding(on_it.speed);
        if (motion != 0) {
            out.chosen_side = motion;
            Flow there = flow_on(k, motion);
            if (there.finite() && sign_beyond_rounding(there.speed) * motion < 0) {
                // It comes back from there: to slide, or to go on to the other side.
                Flow beyond = flow_on(k, -motion);
                if (!beyond.finite() || sign_beyond_rounding(beyond.speed) * motion > 0) {
                    if (there.limited || beyond.limited || !beyond.finite())
                        host_.refuse_slide(t_, slots_of({k}));
                    slide_along(k);
                    return;
                }
                out.chosen_side = -motion;
                there = std::move(beyond);
            }
            out.flow_jumps_on_surface = differ(on_it, there);
            out.from_parked_cascade = second_order_ && !out.from_hit && out.exact_on;
            keep_limit(k, there);
            return;
        }
        out.chosen_side = way;
        if (out.chosen_side == 0) {
            out.chosen_side = side_a_little_later(k, on_it);
            out.from_parked_cascade = out.chosen_side != 0;
        }
        out.parked = out.chosen_side == 0;
        // Whether a branch off the surface differs, for the refusal of columns that start on it.
        if (!out.parked) {
            out.flow_jumps_on_surface = differ(on_it, flow_on(k, out.chosen_side));
            return;
        }
        const Flow above = flow_on(k, +1);
        const Flow below = flow_on(k, -1);
        out.flow_jumps_on_surface = differ(on_it, above) || differ(on_it, below);
        if (out.from_hit) {
            stop_the_emptied(k, on_it, above);
            stop_the_emptied(k, on_it, below);
        }
    }

    // Tasks on one surface: `way` is -1 for one whose residual falls as the first's rises.
    struct Alike {
        Group tasks;
        std::vector<int> way;
    };

    std::vector<Alike> one_by_one(const Group &group) {
        std::vector<Alike> alike;
        for (const std::size_t k : group) {
            int way = 1;
            const auto it = std::find_if(alike.begin(), alike.end(), [&](const Alike &one) {
                return host_.same_surface(t_, x_, out_[one.tasks.front()].surface, out_[k].surface,
                                          way);
            });
            if (it == alike.end()) {
                alike.push_back(Alike{{k}, {1}});
            } else {
                it->tasks.push_back(k);
                it->way.push_back(way);
            }
        }
        return alike;
    }

    // Whether the sides chosen for tasks on one surface are a place the state can be: one side of
    // it, or the surface itself, where each condition gives what it gives as written.
    bool is_one_place(const Alike &one) const {
        const int first = out_[one.tasks.front()].chosen_side * one.way.front();
        bool one_side = first != 0;
        bool on_it = true;
        for (std::size_t m = 0; m < one.tasks.size(); ++m) {
            const int side = out_[one.tasks[m]].chosen_side;
            one_side = one_side && side * one.way[m] == first;
            on_it = on_it && (side == 0 || side == at_[one.tasks[m]].written_side);
        }
        return one_side || on_it;
    }

    // Surfaces that drive each other: every choice of sides is tried, and the one that agrees
    // with the flow it gives is taken (G9, D16).
    void settle_together(const Group &group) {
        if (group.size() > 8)
            throw std::runtime_error(
                "run_held: too many coupled state switches on their surfaces at one instant (" +
                std::to_string(group.size()) + " > 8)");
        const std::vector<Alike> alike = one_by_one(group);
        std::vector<Sides> agree;
        std::vector<Sides> not_finite;
        Sides s;
        for (std::size_t c = 0; choice(group, c, s); ++c) {
            for (std::size_t p = 0; p < group.size(); ++p)
                out_[group[p]].chosen_side = s.side[p];
            if (!std::all_of(alike.begin(), alike.end(),
                             [&](const Alike &one) { return is_one_place(one); }))
                continue;
            stand_on(group, s.side);
            const Agrees agrees = agrees_with_its_flow(group, s);
            if (agrees == Agrees::Yes) {
                agree.push_back(s);
            } else if (agrees == Agrees::NotFinite) {
                s.motion.clear();
                not_finite.push_back(s);
            }
        }
        if (agree.empty() && not_finite.empty()) {
            slide_together(group, alike);
            return;
        }
        const Sides pick = pick_of(group, agree, not_finite);
        for (std::size_t p = 0; p < group.size(); ++p) {
            SettledSurface &out = out_[group[p]];
            out.chosen_side = pick.side[p];
            out.was_coupled = true;
            out.flow_jumps_on_surface = true;
            out.parked = p < pick.motion.size() && pick.motion[p] == 0;
            for (const std::size_t peer : group)
                if (peer != group[p])
                    out.scc_surfaces.push_back(out_[peer].surface);
        }
        stand_on(group, pick.side);
    }

    // The `c`-th choice of a side for each surface of `group`: false past the last.
    bool choice(const Group &group, std::size_t c, Sides &s) const {
        s.side.resize(group.size());
        s.motion.assign(group.size(), 0);
        for (std::size_t p = 0; p < group.size(); ++p) {
            const std::size_t sides = at_[group[p]].two_sided ? 2 : 3;
            const int nth = static_cast<int>(c % sides);
            s.side[p] = sides == 2 ? 2 * nth - 1 : nth - 1;
            c /= sides;
        }
        return c == 0;
    }

    // Reads the flow on the branches now set, on the surface itself: unlike a surface alone, one
    // of a group is not read by one-sided limits.
    Agrees agrees_with_its_flow(const Group &group, Sides &s) {
        Flow flow(n_);
        integ_.flows_with_scale(t_, x_, flow.f.data(), flow.scale.data(), flow.terms.data());
        if (!all_finite(flow.f))
            return Agrees::NotFinite;
        for (std::size_t p = 0; p < group.size(); ++p) {
            const crossing::Sum speed = speed_of(group[p], flow);
            if (!std::isfinite(speed.value) || !std::isfinite(speed.scale))
                return Agrees::NotFinite;
            const int motion = sign_beyond_rounding(speed);
            s.motion[p] = motion;
            const int side = s.side[p];
            const bool agrees = side == 0                 ? motion == 0
                                : at_[group[p]].two_sided ? side * motion >= 0
                                                          : side * motion > 0;
            if (!agrees)
                return Agrees::No;
        }
        return Agrees::Yes;
    }

    // Which of the choices that `agree` is the model's: the sides as written where they are one
    // (D13), else the one with every parked surface as written (G9), else none (D16).
    Sides pick_of(const Group &group, const std::vector<Sides> &agree,
                  const std::vector<Sides> &not_finite) {
        std::vector<int> written;
        for (const std::size_t k : group)
            written.push_back(at_[k].written_side);
        const auto as_written = [&](const std::vector<Sides> &from) {
            return std::find_if(from.begin(), from.end(),
                                [&](const Sides &s) { return s.side == written; });
        };
        if (agree.empty()) {
            // For check_flows to refuse as not finite (D8): NaN is no slide.
            const auto it = as_written(not_finite);
            return it != not_finite.end() ? *it : not_finite.front();
        }
        if (agree.size() == 1)
            return agree.front();
        const auto it = as_written(agree);
        if (it != agree.end())
            return *it;
        const auto parks_as_written = [&](const Sides &s) {
            for (std::size_t p = 0; p < group.size(); ++p)
                if (s.motion[p] == 0 && s.side[p] != written[p])
                    return false;
            return true;
        };
        if (std::count_if(agree.begin(), agree.end(), parks_as_written) != 1)
            host_.refuse_branch_not_unique(t_, slots_of(group));
        return *std::find_if(agree.begin(), agree.end(), parks_as_written);
    }

    // Surfaces that drive each other, of which one slid along or more: none agrees on its sides.
    // Those that are one surface are slid along, or stand on their sides of it, together.
    void slide_together(const Group &group, const std::vector<Alike> &alike) {
        if (slides_ == nullptr)
            host_.refuse_slide(t_, slots_of(group));
        std::size_t choices = 1;
        for (std::size_t p = 0; p < alike.size(); ++p)
            choices *= 3;
        // Where all of them slide and hold together, no other choice agrees: each speed falls as
        // its own weight grows, whatever the others do.
        const std::size_t all = choices / 2;
        if (!(stand_or_slide(alike, all) && slides_agree(alike, all))) {
            end_slides(alike);
            stand_or_slide(alike, the_one_that_agrees(group, alike, choices));
        }
        for (const std::size_t k : group) {
            out_[k].was_coupled = true;
            out_[k].flow_jumps_on_surface = true;
        }
    }

    std::size_t the_one_that_agrees(const Group &group, const std::vector<Alike> &alike,
                                    std::size_t choices) {
        std::vector<std::size_t> agree;
        for (std::size_t c = 0; c < choices; ++c) {
            if (stand_or_slide(alike, c) && slides_agree(alike, c))
                agree.push_back(c);
            end_slides(alike);
        }
        if (agree.empty())
            host_.refuse_slide(t_, slots_of(group));
        if (agree.size() > 1)
            host_.refuse_branch_not_unique(t_, slots_of(group));
        return agree.front();
    }

    // In the `c`-th choice, whether each is below its surface (-1), above it (1) or slides (0).
    static int nth_side(std::size_t c, std::size_t p) {
        for (; p > 0; --p)
            c /= 3;
        return static_cast<int>(c % 3) - 1;
    }

    // Sets the `c`-th choice. False where none slides, or the run cannot slide along one that does.
    bool stand_or_slide(const std::vector<Alike> &alike, std::size_t c) {
        bool any = false;
        for (std::size_t p = 0; p < alike.size(); ++p) {
            const int side = nth_side(c, p);
            any = any || side == 0;
            for (std::size_t m = 0; m < alike[p].tasks.size(); ++m) {
                const std::size_t k = alike[p].tasks[m];
                out_[k].chosen_side = side == 0 ? at_[k].written_side : side * alike[p].way[m];
                stand_on(k, out_[k].chosen_side);
            }
        }
        for (std::size_t p = 0; any && p < alike.size(); ++p)
            if (nth_side(c, p) == 0 && !begin_slide(alike[p].tasks.front()))
                return false;
        return any;
    }

    void end_slides(const std::vector<Alike> &alike) {
        for (const Alike &one : alike)
            slides_->end(out_[one.tasks.front()].surface);
        integ_.parameters_changed();
    }

    // Whether the slides of the choice set hold the state, and the flow along them takes it off
    // every other surface to the side chosen.
    bool slides_agree(const std::vector<Alike> &alike, std::size_t c) {
        if (!slides_->holds(t_, x_))
            return false;
        Flow flow(n_);
        integ_.flows_with_scale(t_, x_, flow.f.data(), flow.scale.data(), flow.terms.data());
        for (std::size_t p = 0; p < alike.size(); ++p) {
            const int side = nth_side(c, p);
            if (side == 0)
                continue;
            flow.speed = speed_of(alike[p].tasks.front(), flow);
            if (!flow.finite() || sign_beyond_rounding(flow.speed) != side)
                return false;
        }
        return true;
    }

    // The flow with surface `k` on `side`, which is left set.
    Flow flow_on(std::size_t k, int side) {
        stand_on(k, side);
        Flow flow(n_);
        read_on_side(integ_, t_, x_, out_[k], side, flow);
        flow.speed = speed_of(k, flow);
        return flow;
    }

    // The speed of surface `k`'s residual on `flow`: exact where its partials are known, else a
    // difference along the flow. A symbol may have none (SBML's `rateOf(S)`), and one may
    // overflow where the residual does not: the slope of `1/(1 + exp(u))` is not a number from
    // u = 710 on.
    crossing::Sum speed_of(std::size_t k, const Flow &flow) {
        const SettledSurface &out = out_[k];
        if (!out.sp.empty() || out.gt != 0.0) {
            const crossing::Sum exact =
                sparse_dot_plus_scaled(out.sp, out.gx, flow.f, flow.scale, flow.terms, out.gt);
            if (std::isfinite(exact.value) && std::isfinite(exact.scale))
                return exact;
        }
        const double h = 1e-7 * std::max(1.0, std::fabs(t_));
        const std::vector<double> ahead = state_after(h, flow);
        const double g0 = host_.eval_root(out.surface, t_, x_);
        const double g1 = host_.eval_root(out.surface, t_ + h, ahead.data());
        const double rate = (std::isfinite(g0) && std::isfinite(g1)) ? (g1 - g0) / h : 0.0;
        crossing::Sum s;
        s.value = rate;
        s.scale = std::fabs(rate);
        s.terms = rate != 0.0 ? 1 : 0;
        return s;
    }

    std::vector<double> state_after(double h, const Flow &flow) const {
        std::vector<double> x(x_, x_ + n_);
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] += h * flow.f[i];
        return x;
    }

    // The side `flow` carries a surface at rest to a little later, 0 where it stays: a bend
    // elsewhere can leave its speed at zero and its acceleration not, as `q - A > 0` leaves
    // `parked_zero_window`'s B.
    int side_a_little_later(std::size_t k, const Flow &flow) {
        const SettledSurface &out = out_[k];
        if (!second_order_ || !out.exact_on || out.from_hit || !all_finite(flow.f) ||
            std::all_of(flow.f.begin(), flow.f.end(), [](double v) { return v == 0.0; }))
            return 0;
        const double delta = 1e-7 * std::max(1.0, std::fabs(t_));
        Flow then(n_);
        const auto side_at = [&](const std::vector<double> &x) {
            integ_.flows_with_scale(t_ + delta, x.data(), then.f.data(), then.scale.data(),
                                    then.terms.data());
            if (!all_finite(then.f))
                return 0;
            std::vector<int> sp;
            std::vector<double> gx;
            double gt = 0.0;
            host_.eval_root_grad(out.surface, t_ + delta, x.data(), sp, gx, gt);
            if (!sp.empty() || gt != 0.0)
                then.speed = sparse_dot_plus_scaled(sp, gx, then.f, then.scale, then.terms, gt);
            return then.finite() ? sign_beyond_rounding(then.speed) : 0;
        };
        const int side = side_at(state_after(delta, flow));
        if (side != 0 || !comes_to_move(k, flow, then, delta))
            return side;
        // It may be further down a row of pools that fill from one another.
        StepAhead ahead(integ_, t_, x_, nullptr, flow.f, {});
        return ahead.go(delta) ? side_at(ahead.x()) : 0;
    }

    // Whether anything surface `k` reads comes to move: what `flow` moves, what those feed, as
    // `then`, the flow a little later, has it, and so on. In MODEL1006230090 dozens of empty pools
    // rest on a surface of their own, and none of them ever fills.
    bool comes_to_move(std::size_t k, const Flow &flow, Flow then, double delta) {
        const std::vector<int> &reads = out_[k].sp;
        std::vector<char> moves(n_, 0);
        const auto note = [&](const Flow &by) {
            bool more = false;
            for (std::size_t i = 0; i < moves.size(); ++i) {
                if (moves[i] || by.f[i] == 0.0)
                    continue;
                moves[i] = 1;
                more = true;
            }
            return more;
        };
        note(flow);
        while (note(then)) {
            if (!all_finite(then.f))
                return true;
            integ_.flows(t_ + delta, state_after(delta, then).data(), then.f.data());
        }
        return reads.empty() || std::any_of(reads.begin(), reads.end(), [&](int i) {
                   return moves[static_cast<std::size_t>(i)] != 0;
               });
    }

    void keep_limit(std::size_t k, const Flow &flow) {
        if (!flow.limited)
            return;
        changed_.limit = flow.f;
        changed_.has_limit = true;
        limit_of_ = k;
    }

    // Of several surfaces, the one that asked for a limit may have been read with another still
    // on its old branch: it is read again on the branches all were left on.
    void read_limit_again() {
        if (!changed_.has_limit || at_.size() < 2)
            return;
        Flow flow(n_);
        const SettledSurface &out = out_[limit_of_];
        read_on_side(integ_, t_, x_, out, out.chosen_side, flow);
        changed_.limit = std::move(flow.f);
        changed_.has_limit = flow.limited;
    }

    // ── The branches ──

    void stand_on(std::size_t k, int side) { stand_on(Group{k}, {side}); }

    void stand_on(const Group &group, const std::vector<int> &sides) {
        std::vector<HeldFlip> flips;
        for (std::size_t p = 0; p < group.size(); ++p) {
            const Surface &s = at_[group[p]];
            for (std::size_t j = 0; j < s.root->slots.size(); ++j) {
                const HeldRootSlot &sl = s.root->slots[j];
                flips.push_back(HeldFlip{sl.slot, s.value(sides[p], j), sl.in_rhs, {}, {}});
            }
        }
        set_slots(flips);
    }

    void set_slots(const std::vector<HeldFlip> &flips) {
        host_.flip(flips);
        bool dep_rhs = false;
        host_.update_dependents(t_, x_, dep_rhs);
        integ_.parameters_changed();
    }

    std::vector<int> slots_of(const Group &group) const {
        std::vector<int> slots;
        for (const std::size_t k : group)
            for (const HeldRootSlot &sl : at_[k].root->slots)
                slots.push_back(sl.slot);
        return slots;
    }

    void remember_slots() {
        for (const Surface &s : at_)
            for (const HeldRootSlot &sl : s.root->slots)
                held_.push_back(host_.branch(sl.slot));
        for (const HeldDependent &dep : plan_.dependents)
            dependents_held_.push_back(host_.branch(dep.slot));
    }

    // Leaves every surface on its side, and says what differs from the slots remembered.
    void note_what_changed() {
        std::vector<int> sides;
        Group all;
        auto was = held_.begin();
        for (std::size_t k = 0; k < at_.size(); ++k) {
            SettledSurface &out = out_[k];
            all.push_back(k);
            sides.push_back(out.chosen_side);
            for (std::size_t j = 0; j < at_[k].root->slots.size(); ++j) {
                const HeldRootSlot &sl = at_[k].root->slots[j];
                const bool flipped = !same_value(at_[k].value(out.chosen_side, j), *was++);
                const bool rhs_jump = sl.in_rhs && sl.is_jump;
                out.has_rhs_jump = out.has_rhs_jump || rhs_jump;
                out.flipped = out.flipped || flipped;
                out.rhs_jump_flipped = out.rhs_jump_flipped || (flipped && rhs_jump);
                changed_.rhs = changed_.rhs || (flipped && sl.in_rhs);
            }
            changed_.any = changed_.any || out.flipped;
            const bool slides = slides_ != nullptr && slides_->on(out.surface);
            if (at_[k].slid || slides)
                changed_.any = changed_.rhs = true; // on a slide until now, or from now on
            if (at_[k].slid && !slides)
                slides_->leaves(out.surface, out.chosen_side);
        }
        stand_on(all, sides);
        for (std::size_t d = 0; d < plan_.dependents.size(); ++d) {
            if (same_value(host_.branch(plan_.dependents[d].slot), dependents_held_[d]))
                continue;
            changed_.any = true;
            changed_.rhs = changed_.rhs || plan_.dependents[d].in_rhs;
        }
    }

    Integrator &integ_;
    Host &host_;
    const HeldPlan &plan_;
    const double t_;
    const double *x_;
    std::vector<double> x_emptied_; // what x_ is, once a species has emptied
    const int n_;
    const bool second_order_;
    Slides *const slides_; // null in a run that follows none
    std::vector<Surface> at_;
    std::vector<SettledSurface> out_; // one a surface, in the same order
    std::vector<double> held_;        // the slots of `at_`, one after another, as found
    std::vector<double> dependents_held_;
    SettledBranches changed_;
    std::size_t limit_of_ = 0;
};

} // namespace

SettledBranches classify_surfaces(Integrator &integ, Host &host, const HeldPlan &plan, double t,
                                  const double *x, const std::vector<SurfaceTask> &tasks,
                                  bool second_order, std::vector<SettledSurface> *settled_out) {
    if (tasks.empty())
        return {};
    Classifier classifier(integ, host, plan, t, x, tasks, second_order);
    SettledBranches changed = classifier.classify();
    if (settled_out != nullptr)
        for (SettledSurface &out : classifier.settled())
            settled_out->push_back(std::move(out));
    return changed;
}

} // namespace bngsim::held
