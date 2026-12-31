// Which side of its surface each state switch of a held run is on. See held_settle.hpp.

#include "held_settle.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <set>
#include <utility>

namespace bngsim::held {

namespace {

// Tells a surface's residual moved by another switch's flip, as `floor((t %
// 24)/6)`'s is from 4 to 0 where `t % 24` starts again, from one that stands
// where it did to within the rounding of the instant's place (G7's band).
class ResidualMove {
  public:
    ResidualMove(Integrator &integ, Host &host, double t, const double *x)
        : integ_(integ), host_(host), t_(t), x_(x) {}

    void stand_at(const double *x) { x_ = x; }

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

// Settles every rooted surface of the plan at one instant.
class RootSettler {
  public:
    RootSettler(Integrator &integ, Host &host, const HeldPlan &plan, double t, const double *x,
                RootSettleInfo *info, const std::vector<double> *u_arrived)
        : integ_(integ), host_(host), slides_(host.slides()), plan_(plan), t_(t), x_(x),
          info_(info), n_roots_(plan.roots.size()), move_(integ, host, t, x),
          leapt_(n_roots_, false), taken_(n_roots_, false), flipped_before_(u_arrived != nullptr) {
        host_.eval_roots(t_, x_, u_now_);
        u_read_ = u_arrived != nullptr ? *u_arrived : u_now_;
        if (info_ != nullptr)
            remember_slots();
    }

    SettledRoots settle(const std::vector<RootHit> &hits, bool second_order) {
        take_slides(hits);
        for (const RootHit &hit : hits)
            take_hit(hit);
        sweep_others();
        // A flip can move another root's residual, as mod_state's `b_mod` moves
        // `0.5 - (X - b_mod)`: until none flips.
        for (std::size_t pass = 0; pass <= n_roots_ && !tasks_.empty(); ++pass) {
            std::vector<SurfaceTask> later = hold_readers_back();
            const bool flipped = classify(pass, second_order);
            if (!flipped && later.empty())
                break;
            tasks_ = std::move(later);
            host_.eval_roots(t_, x_, u_now_);
            sweep_others();
        }
        if (info_ != nullptr)
            list_changes();
        host_.sync_root_cells(t_, x_);
        return std::move(out_);
    }

  private:
    struct AsFound {
        double value = 0.0;
        int surface = -1;
        bool in_rhs = false;
    };

    const HeldRoot &root(int r) const { return plan_.roots[static_cast<std::size_t>(r)]; }

    // The slots before any flip, for the before and after lists the columns' jumps are worked
    // out from (issue #2055).
    void remember_slots() {
        *info_ = RootSettleInfo{};
        for (std::size_t r = 0; r < n_roots_; ++r)
            for (const HeldRootSlot &sl : plan_.roots[r].slots)
                as_found_.emplace(sl.slot,
                                  AsFound{host_.branch(sl.slot), static_cast<int>(r), sl.in_rhs});
    }

    // Every surface the run slides along, to be classified again on the flows as they are now. One
    // an event has moved the state off is slid along no more.
    void take_slides(const std::vector<RootHit> &hits) {
        if (slides_ == nullptr || !slides_->any())
            return;
        const auto ends_a_slide = [&](const RootHit &hit) {
            return hit.surface >= 0 && slides_->on(hit.surface);
        };
        const bool nothing_else =
            !flipped_before_ && std::all_of(hits.begin(), hits.end(), ends_a_slide);
        std::vector<int> off;
        for (int r = 0; r < static_cast<int>(n_roots_); ++r) {
            if (!slides_->on(r))
                continue;
            if (!slides_->within_tolerance(t_, x_, r)) {
                off.push_back(r);
                continue;
            }
            SurfaceTask task;
            task.surface = r;
            task.boundary = slides_->boundary(r);
            task.exact_on = u_now_[static_cast<std::size_t>(r)] == task.boundary;
            if (nothing_else && std::any_of(hits.begin(), hits.end(), [&](const RootHit &hit) {
                    return hit.surface == slides_->lead(r);
                }))
                task.slide_exit_side = slides_->side_left_for(t_, x_, r);
            taken_[static_cast<std::size_t>(r)] = true;
            tasks_.push_back(task);
        }
        for (const int r : off)
            end_slide(r);
    }

    void end_slide(int r) {
        if (slides_ == nullptr || !slides_->on(r))
            return;
        slides_->end(r);
        integ_.parameters_changed();
        out_.rhs = out_.roots = true;
    }

    // A surface the integrator stopped at, unless a flip has moved its residual since.
    void take_hit(const RootHit &hit) {
        if (hit.grazing_near_miss || hit.surface < 0 ||
            static_cast<std::size_t>(hit.surface) >= n_roots_)
            return;
        const auto r = static_cast<std::size_t>(hit.surface);
        if (taken_[r])
            return;
        const double u = u_now_[r];
        if (move_.moved(hit.surface, u_read_[r], u)) {
            if (info_ != nullptr)
                info_->moved_off.push_back(hit.surface);
            return;
        }
        // At a pole or a jump of its own the residual has no zero to stand on, and its gradient
        // does not say which way it goes: `tan(Y)` rises on both sides of the pole it falls across.
        // The state is past it, on the side it is read on (sweep_others).
        if (hit.leaps) {
            leapt_[r] = true;
            return;
        }
        taken_[r] = true;
        SurfaceTask task;
        task.surface = hit.surface;
        task.from_hit = true;
        task.boundary = boundary_of(hit, u);
        task.exact_on = u == task.boundary;
        if (plan_.roots[r].surface_kind == HeldSurfaceKind::Zero && hit.parked_exit && u != 0.0)
            task.parked_exit_side = u > 0.0 ? +1 : -1;
        tasks_.push_back(task);
    }

    double boundary_of(const RootHit &hit, double u) {
        const HeldRoot &at = root(hit.surface);
        if (at.surface_kind == HeldSurfaceKind::Zero)
            return 0.0;
        double lo = 0.0;
        double hi = 0.0;
        cell_bounds_of(at, host_.branch(at.slots[0].slot),
                       host_.eval_roundn_scale(hit.surface, 0, t_, x_), lo, hi);
        if (hit.boundary < 0 && std::isfinite(lo))
            return lo;
        if (hit.boundary > 0 && std::isfinite(hi))
            return hi;
        double on = 0.0;
        return on_exact_surface(at, u, on) ? on : std::round(u);
    }

    // Reads every surface not taken where it now stands. One exactly on its boundary is taken (a
    // parked switch, as a time switch or another root flips); one off it whose slots disagree
    // with its residual (`mod_state`'s `X % 1 < 0.5` after `b_mod` flipped) is set to the side
    // it is on. A flip here can move another's residual in turn.
    void sweep_others() {
        for (std::size_t sweep = 0; sweep <= n_roots_; ++sweep) {
            for (std::size_t r = 0; r < n_roots_; ++r)
                if (taken_[r] && move_.moved(static_cast<int>(r), u_read_[r], u_now_[r]))
                    give_back(static_cast<int>(r));
            std::vector<HeldFlip> flips;
            for (std::size_t r = 0; r < n_roots_; ++r)
                if (!taken_[r] && !take_if_on_its_surface(static_cast<int>(r)))
                    set_to_its_side(static_cast<int>(r), flips);
            if (flips.empty())
                return;
            host_.flip(flips);
            bool dep_rhs = false;
            if (host_.update_dependents(t_, x_, dep_rhs))
                out_.rhs = out_.rhs || dep_rhs;
            integ_.parameters_changed();
            host_.eval_roots(t_, x_, u_now_);
        }
    }

    // A surface taken that another's flip has moved off its boundary.
    void give_back(int r) {
        taken_[static_cast<std::size_t>(r)] = false;
        end_slide(r);
        tasks_.erase(std::remove_if(tasks_.begin(), tasks_.end(),
                                    [&](const SurfaceTask &task) { return task.surface == r; }),
                     tasks_.end());
        if (info_ == nullptr)
            return;
        info_->moved_off.push_back(r);
        std::vector<int> &onto = info_->moved_onto;
        onto.erase(std::remove(onto.begin(), onto.end(), r), onto.end());
    }

    bool take_if_on_its_surface(int r) {
        const auto ur = static_cast<std::size_t>(r);
        const double u = u_now_[ur];
        double boundary = 0.0;
        const bool exact = on_exact_surface(root(r), u, boundary);
        // One another's flip moved onto a surface may stand beside it by the rounding of the
        // instant's place, where the flow takes it across; one that stands still is on the side
        // it is read on.
        // Beside a pole, where the residual moves without bound, everything is within the band.
        const bool onto =
            !leapt_[ur] && move_.moved(r, u_read_[ur], u) &&
            (exact || (nearest_surface(root(r), u, boundary) && move_.speed(r) > 0.0 &&
                       std::fabs(u - boundary) <= move_.band(r, u, boundary)));
        u_read_[ur] = u;
        if (!exact && !onto)
            return false;
        taken_[ur] = true;
        SurfaceTask task;
        task.surface = r;
        task.boundary = boundary;
        task.exact_on = exact;
        tasks_.push_back(task);
        if (onto) {
            for (const HeldRootSlot &sl : root(r).slots)
                set_directly_.insert(sl.slot);
            if (info_ != nullptr)
                info_->moved_onto.push_back(r);
        }
        return true;
    }

    void set_to_its_side(int r, std::vector<HeldFlip> &flips) {
        const HeldRoot &at = root(r);
        for (std::size_t j = 0; j < at.slots.size(); ++j) {
            const HeldRootSlot &sl = at.slots[j];
            const double scale = host_.eval_roundn_scale(r, static_cast<int>(j), t_, x_);
            const double want = slot_value_at(sl, u_now_[static_cast<std::size_t>(r)], scale);
            if (same_value(want, host_.branch(sl.slot)))
                continue;
            flips.push_back(HeldFlip{sl.slot, want, sl.in_rhs, {}, {}});
            set_directly_.insert(sl.slot);
            out_.roots = true;
            out_.rhs = out_.rhs || sl.in_rhs;
        }
    }

    // Takes out of `tasks_`, and returns, the ones that read a slot of another of them.
    std::vector<SurfaceTask> hold_readers_back() {
        const std::vector<bool> held_back = readers_of_tasks(plan_, tasks_);
        std::vector<SurfaceTask> first;
        std::vector<SurfaceTask> later;
        for (std::size_t k = 0; k < tasks_.size(); ++k)
            (held_back[k] ? later : first).push_back(tasks_[k]);
        tasks_ = std::move(first);
        return later;
    }

    bool classify(std::size_t pass, bool second_order) {
        SettledBranches got =
            classify_surfaces(integ_, host_, plan_, t_, x_, tasks_, second_order || pass > 0,
                              info_ != nullptr ? &info_->surfaces : nullptr);
        out_.roots = out_.roots || got.any;
        out_.rhs = out_.rhs || got.rhs;
        // A slide takes every surface that is the same one with it.
        for (std::size_t r = 0; slides_ != nullptr && r < n_roots_; ++r)
            if (!taken_[r] && slides_->on(static_cast<int>(r))) {
                taken_[r] = true;
                u_read_[r] = u_now_[r];
            }
        if (!got.emptied.empty())
            put_at_0(got.emptied);
        if (got.has_limit) {
            out_.limit = std::move(got.limit);
            out_.has_limit = true;
        } else if (pass > 0 && got.rhs) {
            // A slot a rate reads was flipped with no limit of its own: an earlier one is stale.
            out_.has_limit = false;
        }
        return got.any || !got.emptied.empty();
    }

    // Reads every surface with the species that have emptied at 0. That moves a residual by a
    // rounding, which is not what `moved` looks for.
    void put_at_0(const std::vector<int> &emptied) {
        out_.emptied.insert(out_.emptied.end(), emptied.begin(), emptied.end());
        std::vector<double> u;
        host_.eval_roots(t_, x_, u);
        if (x_emptied_.empty())
            x_emptied_.assign(x_, x_ + integ_.size());
        for (const int j : emptied)
            x_emptied_[static_cast<std::size_t>(j)] = 0.0;
        x_ = x_emptied_.data();
        host_.eval_roots(t_, x_, u_now_);
        for (std::size_t r = 0; r < n_roots_; ++r)
            if (!move_.moved(static_cast<int>(r), u_read_[r], u[r]))
                u_read_[r] = u_now_[r];
        move_.stand_at(x_);
    }

    void list_changes() {
        for (const auto &[slot, was] : as_found_) {
            const double now = host_.branch(slot);
            if (same_value(now, was.value))
                continue;
            info_->changed_flips.push_back(HeldFlip{slot, now, was.in_rhs, {}, {}});
            info_->changed_old.push_back(was.value);
            // One set directly (`mod_state`'s inner comparison after `b_mod` stepped) has no
            // surface of its own here, and takes the driving crossing's τ.
            info_->changed_surface.push_back(set_directly_.count(slot) > 0 ? -1 : was.surface);
        }
    }

    Integrator &integ_;
    Host &host_;
    Slides *const slides_; // null in a run that follows none
    const HeldPlan &plan_;
    const double t_;
    const double *x_;
    RootSettleInfo *info_;
    const std::size_t n_roots_;
    ResidualMove move_;
    std::vector<double> u_now_;  // each surface's residual now
    std::vector<double> u_read_; // and where its side was last read
    std::vector<bool> leapt_;    // the surfaces crossed at a pole or a jump of the residual
    std::vector<bool> taken_;    // the surfaces in `tasks_`, or classified already
    const bool flipped_before_;  // scheduled flips were made before this
    std::vector<SurfaceTask> tasks_;
    std::map<int, AsFound> as_found_;
    std::set<int> set_directly_;
    SettledRoots out_;
    std::vector<double> x_emptied_; // what x_ is, once a species has emptied
};

} // namespace

SettledRoots settle_roots(Integrator &integ, Host &host, const HeldPlan &plan, double t,
                          const double *x, const std::vector<RootHit> &hits, bool second_order,
                          RootSettleInfo *info, const std::vector<double> *u_arrived) {
    if (host.n_roots() == 0)
        return {};
    return RootSettler(integ, host, plan, t, x, info, u_arrived).settle(hits, second_order);
}

} // namespace bngsim::held
