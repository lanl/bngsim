// Whether the order of two crossings close together matters. See held_order.hpp.

#include "held_order.hpp"

#include <cmath>
#include <cstddef>
#include <unordered_set>
#include <utility>
#include <vector>

namespace bngsim::held {

double tau_of(const HeldFlip &fl, int j) {
    return fl.tau.empty() ? 0.0 : fl.tau[static_cast<std::size_t>(j)];
}

double moves_of(const HeldFlip &fl, int j) {
    return fl.moves.empty() ? 0.0 : fl.moves[static_cast<std::size_t>(j)];
}

double rate_of(const HeldFlip &fl, int j) {
    const double tau = tau_of(fl, j);
    return tau != 0.0 ? tau : moves_of(fl, j); // a tau of NaN is one
}

bool same_to_rounding(double a, double b, double rel_tol) {
    if (!std::isfinite(a) || !std::isfinite(b))
        return false;
    crossing::Sum d;
    d.value = a - b;
    d.scale = std::fabs(a) + std::fabs(b);
    d.terms = (a != 0.0 ? 1 : 0) + (b != 0.0 ? 1 : 0);
    return crossing::zero_to_within_rounding(d) ||
           std::fabs(d.value) <= rel_tol * std::max(std::fabs(a), std::fabs(b));
}

bool taus_agree(double a, double b) { return same_to_rounding(a, b, 0.0); }

std::vector<RateGroup> grouped(const std::vector<std::size_t> &members,
                               const std::function<double(std::size_t)> &rate) {
    std::vector<RateGroup> groups;
    for (const std::size_t k : members) {
        const double tau = rate(k);
        const auto same = std::find_if(groups.begin(), groups.end(),
                                       [&](const RateGroup &g) { return taus_agree(g.tau, tau); });
        if (same != groups.end())
            same->members.push_back(k);
        else
            groups.push_back({tau, {k}});
    }
    return groups;
}

bool orders_agree(double a, double b, double before) {
    crossing::Sum diff;
    diff.value = a - b;
    diff.scale = std::fabs(a) + std::fabs(b) + std::fabs(before);
    diff.terms = 3;
    return crossing::zero_to_within_rounding(diff);
}

bool CornerFlows::commute() const {
    for (std::size_t i = 0; i < f00.size(); ++i) {
        const double corners[] = {f00[i], f10[i], f01[i], f11[i]};
        crossing::Sum c;
        c.value = (f00[i] - f10[i]) - (f01[i] - f11[i]);
        for (const double f : corners) {
            if (!std::isfinite(f))
                return false;
            c.scale += std::fabs(f);
            c.terms += f != 0.0 ? 1 : 0;
        }
        if (!crossing::zero_to_within_rounding(c))
            return false;
    }
    return true;
}

bool flows_agree(const std::vector<double> &a, const std::vector<double> &b) {
    return CornerFlows{a, b, a, a}.commute();
}

namespace {

bool any_in_rhs(const std::vector<HeldFlip> &flips) {
    return std::any_of(flips.begin(), flips.end(), [](const HeldFlip &fl) { return fl.in_rhs; });
}

// Whether a slot is in both: the same switch crossing again.
bool share_a_slot(const std::vector<HeldFlip> &a, const std::vector<HeldFlip> &b) {
    std::unordered_set<int> slots;
    for (const HeldFlip &fl : a)
        slots.insert(fl.slot);
    return std::any_of(b.begin(), b.end(),
                       [&](const HeldFlip &fl) { return slots.count(fl.slot) > 0; });
}

// Whether flip `fl` is known as a bend: it has `moves` alone, in a column that moves it and in one
// that does not. The flows are the same on both of its sides (G5).
bool bends(const HeldFlip &fl) { return fl.tau.empty() && !fl.moves.empty(); }

// Whether column `j` moves a jump of `a` and one of `b` apart. A bend changes neither the flows nor
// how fast the state meets another surface, so that the column is the same whichever comes first.
bool moves_apart(const std::vector<HeldFlip> &a, const std::vector<HeldFlip> &b, int j) {
    for (const HeldFlip &fa : a) {
        if (!fa.in_rhs || bends(fa))
            continue;
        const double tau = tau_of(fa, j);
        for (const HeldFlip &fb : b)
            if (fb.in_rhs && !bends(fb) && !taus_agree(tau, tau_of(fb, j)))
                return true;
    }
    return false;
}

} // namespace

std::vector<HeldFlip> as_held(const Host &host, const std::vector<HeldFlip> &flips) {
    std::vector<HeldFlip> out = flips;
    for (HeldFlip &fl : out)
        fl.value = host.branch(fl.slot);
    return out;
}

bool flow_changes_surface(Host &host, double t, const double *x, const std::vector<int> &surfaces,
                          const std::vector<double> &fa, const std::vector<double> &fb,
                          double rel_tol) {
    for (const int r : surfaces) {
        if (r < 0 || r >= host.n_roots())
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
            diff.terms += (ta != 0.0 ? 1 : 0) + (tb != 0.0 ? 1 : 0);
        }
        if (!crossing::zero_to_within_rounding(diff) &&
            std::fabs(diff.value) > rel_tol * diff.scale)
            return true;
    }
    return false;
}

void check_order(Integrator &integ, Host &host, double t, const double *x, const Flips &cur,
                 const Flips &nbr, std::vector<int> &at_a_tie) {
    if (!any_in_rhs(cur.after) || !any_in_rhs(nbr.after) || share_a_slot(cur.after, nbr.after))
        return;
    std::vector<int> apart;
    for (int j = 0; j < integ.columns(); ++j)
        if (moves_apart(cur.after, nbr.after, j))
            apart.push_back(j);
    if (apart.empty())
        return;

    // Another flip may have set one of these slots since, so each is put back to what it holds.
    const std::vector<HeldFlip> nbr_now = as_held(host, nbr.after);
    const std::vector<HeldFlip> cur_now = as_held(host, cur.after);
    const auto set = [&](const std::vector<HeldFlip> &a, const std::vector<HeldFlip> &b) {
        host.flip(a);
        host.flip(b);
        bool dep_rhs = false;
        host.update_dependents(t, x, dep_rhs);
        integ.parameters_changed();
    };
    const auto flows_on = [&](const std::vector<HeldFlip> &a, const std::vector<HeldFlip> &b) {
        set(a, b);
        std::vector<double> f(static_cast<std::size_t>(integ.size()), 0.0);
        integ.flows(t, x, f.data());
        return f;
    };
    CornerFlows at;
    at.f00 = flows_on(cur.before, nbr.before);
    at.f10 = flows_on(cur.after, nbr.before);
    at.f01 = flows_on(cur.before, nbr.after);
    at.f11 = flows_on(cur.after, nbr.after);
    // `cur` last: a refusal names the switches flipped last.
    set(nbr_now, cur_now);

    if (flow_changes_surface(host, t, x, cur.surfaces, at.f00, at.f01) ||
        flow_changes_surface(host, t, x, nbr.surfaces, at.f00, at.f10) || !at.commute())
        for (const int j : apart)
            add_unique(at_a_tie, j);
}

} // namespace bngsim::held
