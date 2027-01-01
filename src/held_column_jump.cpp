// The sensitivity columns of a held run where its switches change. See held_column_jump.hpp.

#include "held_column_jump.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bngsim::held {

using crossing::sparse_dot_plus;
using crossing::sparse_dot_plus_scaled;

namespace {

double jump_tau(const Integrator &integ, const HeldFlip &fl, int j) {
    const double tau = tau_of(fl, j);
    if (tau != 0.0)
        return tau;
    const double m = moves_of(fl, j);
    return m != 0.0 && std::isfinite(m) && integ.frame_owns(j, m) ? m : 0.0;
}

} // namespace

bool moves_columns(const Integrator &integ, double t, const std::vector<HeldFlip> &flips) {
    const int nc = integ.columns();
    const auto check = [&](const std::vector<double> &v, const char *what) {
        if (!v.empty() && v.size() != static_cast<std::size_t>(nc))
            throw std::invalid_argument("run_held: a flip at t = " + std::to_string(t) + " has " +
                                        std::to_string(v.size()) + " " + what + " entries for " +
                                        std::to_string(nc) + " columns");
    };
    for (const HeldFlip &fl : flips) {
        check(fl.tau, "tau");
        check(fl.moves, "moves");
        if (!fl.in_rhs)
            continue;
        for (int j = 0; j < nc; ++j)
            if (jump_tau(integ, fl, j) != 0.0) // NaN too: refused below
                return true;
    }
    return false;
}

std::vector<double> flows_with(Integrator &integ, Host &host, double t, const double *x,
                               const std::vector<HeldFlip> &flips,
                               const std::vector<HeldFlip> &back) {
    const auto set = [&](const std::vector<HeldFlip> &to) {
        host.flip(to);
        bool dep_rhs = false;
        host.update_dependents(t, x, dep_rhs);
        integ.parameters_changed();
    };
    set(flips);
    std::vector<double> f(static_cast<std::size_t>(integ.size()), 0.0);
    integ.flows(t, x, f.data());
    set(back);
    return f;
}

std::vector<int> Jump::named(const std::vector<int> &beside) const {
    std::vector<int> out = slots_of(flips_);
    for (const int slot : beside)
        add_unique(out, slot);
    return out;
}

std::vector<double> Jump::after(double t, const double *x, const std::vector<double> &f_after,
                                const std::vector<int> &extra_at_a_tie,
                                const std::vector<int> &extra_no_tau,
                                const std::vector<int> &beside) {
    std::vector<double> s = s_before_;
    std::vector<int> at_a_tie;
    std::vector<int> no_tau;
    std::vector<int> one_sided;
    for (int j = 0; j < nc_; ++j) {
        if (contains(extra_no_tau, j)) {
            no_tau.push_back(j);
            continue;
        }
        if (contains(extra_at_a_tie, j)) {
            at_a_tie.push_back(j);
            continue;
        }
        Groups groups;
        bool finite = true;
        bool moved = false;
        for (std::size_t k = 0; k < flips_.after.size(); ++k) {
            const HeldFlip &fl = flips_.after[k];
            if (!fl.in_rhs)
                continue;
            const double tau = jump_tau(integ_, fl, j);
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
        if (groups.size() == 1 && place_ != FlipsAt::kStart) {
            got = step(sj, f_before_, f_after, groups.begin()->first);
        } else {
            const Sides sides = both_orders(t, x, sj, groups, f_after, got);
            if (sides == Sides::kRefused) {
                at_a_tie.push_back(j);
                continue;
            }
            if (sides == Sides::kApart)
                one_sided.push_back(j);
        }
        std::copy(got.begin(), got.end(), s.begin() + static_cast<std::ptrdiff_t>(j * n_));
    }
    if (!at_a_tie.empty() || !no_tau.empty())
        host_.columns().refuse_columns(t, at_a_tie, no_tau, {{}, named(beside)});
    if (!one_sided.empty() && place_ != FlipsAt::kGoneOver)
        host_.columns().note_one_sided(t, one_sided);
    return s;
}

std::vector<double> Jump::step(const double *s, const std::vector<double> &f_a,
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

bool Jump::flows_on(double t, const double *x, const std::vector<std::size_t> &on,
                    std::vector<double> &f) {
    auto hit = partial_.find(on);
    if (hit == partial_.end()) {
        std::vector<HeldFlip> set = flips_.before;
        for (std::size_t k : on)
            set[k].value = flips_.after[k].value;
        hit = partial_.emplace(on, flows_with(integ_, host_, t, x, set, flips_.after)).first;
    }
    f = hit->second;
    return all_finite(f);
}

std::vector<double> Jump::in_order(double t, const double *x, const double *s, const Groups &groups,
                                   const std::vector<double> &f_after, bool increasing,
                                   std::vector<double> &scale, std::vector<std::size_t> &terms) {
    std::vector<std::pair<double, const std::vector<std::size_t> *>> order;
    for (const auto &[tau, members] : groups)
        order.emplace_back(tau, &members);
    if (!increasing)
        std::reverse(order.begin(), order.end());
    const auto count = [&](const std::vector<double> &f, double tau) {
        for (std::size_t i = 0; i < n_; ++i) {
            const double term = std::fabs(f[i] * tau);
            if (term != 0.0) {
                scale[i] += term;
                ++terms[i];
            }
        }
    };
    std::vector<double> out(s, s + n_);
    std::vector<double> f_prev = f_before_;
    std::vector<std::size_t> on;
    for (std::size_t g = 0; g < order.size(); ++g) {
        double tau = order[g].first;
        if (place_ == FlipsAt::kStart)
            tau = increasing ? std::max(tau, 0.0) : std::min(tau, 0.0);
        on.insert(on.end(), order[g].second->begin(), order[g].second->end());
        std::sort(on.begin(), on.end());
        std::vector<double> f_next;
        if (g + 1 == order.size())
            f_next = f_after;
        else if (!flows_on(t, x, on, f_next))
            return {};
        if (tau != 0.0) {
            count(f_prev, tau);
            count(f_next, tau);
            out = step(out.data(), f_prev, f_next, tau);
        }
        f_prev = std::move(f_next);
    }
    return out;
}

Jump::Sides Jump::both_orders(double t, const double *x, const double *s, const Groups &groups,
                              const std::vector<double> &f_after, std::vector<double> &got) {
    std::vector<double> scale(n_, 0.0);
    std::vector<std::size_t> terms(n_, 0);
    std::vector<double> up = in_order(t, x, s, groups, f_after, true, scale, terms);
    const std::vector<double> down = in_order(t, x, s, groups, f_after, false, scale, terms);
    bool same = !up.empty() && !down.empty();
    for (std::size_t i = 0; same && i < n_; ++i) {
        crossing::Sum diff;
        diff.value = up[i] - down[i];
        diff.scale = scale[i] + 2.0 * std::fabs(s[i]);
        diff.terms = terms[i] + (s[i] != 0.0 ? 2 : 0);
        same = crossing::zero_to_within_rounding(diff);
    }
    if (!same && (up.empty() || !flips_.surfaces.empty()))
        return Sides::kRefused;
    got = std::move(up);
    return same ? Sides::kSame : Sides::kApart;
}

namespace {

// The entries of the columns' right-hand side that go as a power of the time
// since a restart at (t, x) just past it, and a window over which they can be
// handed to the integrator (issue #2059). `fs` is that right-hand side at
// (t, x) itself, where an entry on its surface is not finite.
//
// Between crossings the state leaves the surface at a steady rate over a time
// short enough, so (X - Xth)^(p - 1) is b·w^(p - 1) a time w after, beside
// terms that hold still. No step of the solver's gets the integral of that:
// CVODES cannot take one shorter than a double of the time, over which such a
// power moves by most of itself. So it is worked out here (Window), and the
// integrator is given a straight line with that integral, which ends at the
// value the entry has there.
//
// The powers are found from reads at w, w/2, w/4, ...: the differences of such
// an entry are in the ratio 2^(1 - p), and any of them gives b. They are read
// where the ratio repeats best from one halving to the next: too close, and
// the state is only a few doubles from its surface; too far, and it does not
// leave at a steady rate.
struct Power {
    double w = 0.0;            // the time after the restart it was read at
    double p = 1.0;            // the least exponent among the entries, plus 1
    std::vector<double> b;     // each entry's power there
    std::vector<double> still; // and the rest of it
    std::vector<double> of;    // each entry's own exponent, plus 1
    // How long before the restart the state was on the surface. A restart that lands
    // past it has that much less of the integral ahead: what is behind is in the
    // columns' jump, which reads the flows where the restart is. 0 over a bend, which has no
    // jump: the integral is then all ahead.
    double past = 0.0;
};

class Powers {
  public:
    Powers(Integrator &integ, double t, const double *x, const std::vector<double> &f,
           const double *s, const std::vector<double> &fs, bool bend, double window)
        : integ_(integ), bend_(bend), t_(t), x_(x), f_(f), s_(s), here_(fs),
          framed_(integ.columns_in_frames(t)), grows_(fs.size()), on(fs.size()), longest(window) {
        std::transform(fs.begin(), fs.end(), on.begin(),
                       [](double v) { return static_cast<char>(!std::isfinite(v)); });
        // `read` looks up each column's flag, so a short list would be read past its end.
        if (!framed_.empty() && framed_.size() * f.size() != fs.size())
            throw std::logic_error("held run: the integrator gave " +
                                   std::to_string(framed_.size()) + " frame flags for " +
                                   std::to_string(fs.size() / f.size()) + " columns");
    }

    // Whether an entry grows without bound towards the surface, or could not be told not to.
    bool find() {
        if (!(longest > 0.0) || !read(longest) || !read(0.5 * longest))
            return false;
        if (!mark_growing())
            return false;
        for (int j = 2; j < kHalvings; ++j)
            if (!read(std::ldexp(longest, -j)))
                break;
        drop_those_on_the_surface();
        if (reads_.size() < 4) {
            grows_ = on;
            return true;
        }
        if (!tell_growing())
            return false;
        for (std::size_t j = 1; j < size(); ++j)
            if (worst(j) < worst(best_))
                best_ = j;
        return true;
    }

    bool grows(std::size_t k) const { return grows_[k] != 0; }

    // Whether the state moves by too few doubles over the longest window for what is read there to
    // tell whether an entry grows: none moved, or one was read back on the surface.
    bool too_close() const {
        return rounded_back_ || (reads_.size() > 1 && reads_[0].fs == reads_[1].fs);
    }

    // Whether those that grow do so slightly enough for the integrator to resolve, as
    // w^p·log(w) for a small p > 0, which turns back only far closer than any read: what is
    // left of them inside the nearest read is a millionth or less of what the window has.
    bool slight() const {
        const Read &first = reads_.front();
        const Read &last = reads_.back();
        for (std::size_t k = 0; k < on.size(); ++k)
            if (grows_[k] &&
                !(std::fabs(last.fs[k]) * last.w <= 0x1p-20 * std::fabs(first.fs[k]) * first.w))
                return false;
        return true;
    }

    // How many reads a power can be taken at.
    std::size_t size() const { return reads_.size() < 4 ? 0 : reads_.size() - 3; }

    // The nearest to the surface that they were read.
    double nearest() const { return reads_.back().w; }

    // The powers as read `j` has them, with the exponents of the read whose ratios repeat
    // best. False where they do not repeat to kRepeats, or are none of a power with an
    // integral.
    bool at(std::size_t j, Power &out) const {
        if (!(worst(j) < kRepeats))
            return false;
        out = Power{reads_[j].w,
                    1.0,
                    std::vector<double>(on.size()),
                    reads_[j].fs,
                    std::vector<double>(on.size(), 1.0),
                    0.0};
        for (std::size_t k = 0; k < on.size(); ++k)
            if (grows_[k])
                out.of[k] = 1.0 - std::log2(std::max(ratio(best_, k), 1.0));
        out.p = std::min(out.p, *std::min_element(out.of.begin(), out.of.end()));
        if (!(out.p < 1.0) || !(out.p > 0.0))
            return false;
        for (std::size_t k = 0; k < on.size(); ++k) {
            const double r = grows_[k] ? ratio(best_, k) : 1.0;
            if (!(r > 1.0))
                continue;
            out.b[k] = gain(j, k) / (r - 1.0);
            out.still[k] -= out.b[k];
            const double grown = (here_[k] - out.still[k]) / out.b[k];
            if (!bend_ && std::isfinite(grown) && grown > 1.0)
                out.past = std::max(out.past, out.w * std::pow(grown, 1.0 / (out.p - 1.0)));
        }
        return true;
    }

  private:
    static constexpr int kHalvings = 28;
    static constexpr double kRepeats = 1.0 / 256.0;
    static constexpr double kSmooth = 1.0 / 1024.0;

    struct Read {
        double w;
        std::vector<double> fs;
    };

    // The right-hand side a time `w` after the restart. False where an entry is not finite
    // there, as a power of the time is not once `w` is less than its doubles are apart. A power
    // of the state can still be read then, and late in a run it has to be.
    bool read(double w) {
        double at = t_ + w;
        if (std::fabs((at - t_) - w) < 0.25 * w)
            w = at - t_;
        else
            at = t_;
        std::vector<double> xp(x_, x_ + f_.size());
        for (std::size_t i = 0; i < f_.size(); ++i)
            xp[i] += w * f_[i];
        std::vector<double> fp(f_.size());
        std::vector<double> fs(on.size());
        if (!integ_.flows(at, xp.data(), fp.data(), s_, fs.data()))
            return false;
        for (std::size_t k = 0; k < on.size(); ++k)
            if (on[k] && !std::isfinite(fs[k]))
                return false;
        // A frame takes the power out of its column, so that one is left to the integrator. It
        // is read here in no frame, where it would seem to grow.
        for (std::size_t k = 0; !framed_.empty() && k < on.size(); ++k)
            if (framed_[k / f_.size()])
                fs[k] = here_[k];
        reads_.push_back({w, std::move(fs)});
        return true;
    }

    // So close to the surface that the state is rounded back onto it, an entry can have a value
    // again: that of the other side, where the law says `X > Xth`. From the first read with one
    // that has grown up to there and is back where it came from, and stays, none is kept.
    void drop_those_on_the_surface() {
        const auto back = [&](std::size_t j, std::size_t k) {
            const double by = gain(j - 1, k);
            const double grown = reads_[j - 1].fs[k] - reads_[0].fs[k];
            return on[k] && grown * gain(0, k) > 0.0 && by * grown < 0.0 &&
                   std::fabs(by) > 0.5 * std::fabs(grown) &&
                   (j + 1 == reads_.size() || std::fabs(gain(j, k)) <= 0x1p-10 * std::fabs(by));
        };
        for (std::size_t j = 2; j < reads_.size(); ++j)
            for (std::size_t k = 0; k < on.size(); ++k)
                if (back(j, k)) {
                    rounded_back_ = true;
                    reads_.resize(j);
                    return;
                }
    }

    // Marks the entries that move over the longest window as none that is smooth
    // there does. Whether any is marked.
    bool mark_growing() {
        bool any = false;
        for (std::size_t k = 0; k < on.size(); ++k) {
            const double size = std::max(std::fabs(reads_[0].fs[k]), std::fabs(reads_[1].fs[k]));
            if (std::isfinite(size) && std::fabs(gain(0, k)) > kSmooth * size)
                on[k] = 1;
            any = any || on[k];
        }
        return any;
    }

    // What entry `k` gains from read `j` to the next, half as far from the surface.
    double gain(std::size_t j, std::size_t k) const {
        return reads_[j + 1].fs[k] - reads_[j].fs[k];
    }

    // The ratio of an entry's gains, 2^(1 - p). 1 where it moves by its rounding
    // alone, as one that a column of 0 multiplies does.
    double ratio(std::size_t j, std::size_t k) const {
        const double g = gain(j, k);
        const double size = std::max(std::fabs(reads_[j].fs[k]), std::fabs(reads_[j + 1].fs[k]));
        if (std::fabs(g) <= 64.0 * std::numeric_limits<double>::epsilon() * size)
            return 1.0;
        return gain(j + 1, k) / g;
    }

    // How far the ratios of the entries at read `j` are from those at the next,
    // for the worst of them; infinite where one is no power with an integral.
    double worst(std::size_t j) const {
        double off = 0.0;
        for (std::size_t k = 0; k < on.size(); ++k) {
            if (!grows_[k])
                continue;
            const double r = ratio(j, k);
            const double next = ratio(j + 1, k);
            if (r == 1.0 && next == 1.0)
                continue;
            if (!(r > 0.0) || !(r < 2.0) || !(next < 2.0))
                return std::numeric_limits<double>::infinity();
            off = std::max(off, std::fabs(next / r - 1.0));
        }
        return off;
    }

    // Marks as growing the entries that gain more from a halving than from the one before
    // it, close to the surface: w^p·log(w) does so further off, and is 0 on it. The others
    // are left to the integrator but where they are not finite on the surface. Whether
    // any grows.
    bool tell_growing() {
        bool any = false;
        for (std::size_t k = 0; k < on.size(); ++k) {
            grows_[k] = on[k] && !(ratio(size() / 2, k) <= 1.0);
            on[k] = grows_[k] || !std::isfinite(here_[k]);
            any = any || grows_[k];
        }
        return any;
    }

    Integrator &integ_;
    const bool bend_;
    double t_;
    const double *x_;
    const std::vector<double> &f_;
    const double *s_;
    const std::vector<double> &here_;
    const std::vector<char> framed_;
    std::vector<Read> reads_;
    std::vector<char> grows_;
    std::size_t best_ = 0; // the read whose ratios repeat best
    bool rounded_back_ = false;

  public:
    std::vector<char> on; // the entries a window has to carry
    const double longest;
};

// The state and the columns over the first `q_end` of time past the surface, by the
// classical Runge-Kutta method, in two parts and in variables in which such a power keeps
// the method's order: u = (q/w)^(p/4) up to the time w the powers were read at, and log(q)
// from there on.
class Window {
  public:
    Window(Integrator &integ, double t, const double *x0, const std::vector<double> &f,
           const Power &power, double q_end)
        : integ_(integ), t_(t), x0_(x0), f_(f), of_(power), q_end_(q_end) {}

    double length() const { return q_end_ - of_.past; }

    bool run(int steps, const double *s0) {
        x.assign(x0_, x0_ + f_.size());
        s.assign(s0, s0 + of_.b.size());
        const double from = std::pow(of_.past / of_.w, 0.25 * of_.p);
        const double log_w = std::log(of_.w);
        const double log_end = std::log(q_end_);
        return march(steps, from, 1.0, &Window::by_the_read) &&
               march(steps, log_w, log_end, &Window::by_the_flows) && all_finite(x) &&
               all_finite(s);
    }

    // The columns' right-hand side at the end.
    bool end(std::vector<double> &fs) {
        std::vector<double> fp(f_.size());
        fs.resize(s.size());
        return integ_.flows(t_ + length(), x.data(), fp.data(), s.data(), fs.data());
    }

    std::vector<double> x;
    std::vector<double> s;

  private:
    struct Slope {
        std::vector<double> x;
        std::vector<double> s;
    };
    using Slopes = bool (Window::*)(double v, const std::vector<double> &xr,
                                    const std::vector<double> &sr, Slope &d);

    bool march(int steps, double from, double to, Slopes slopes) {
        static constexpr double share[] = {0.0, 0.5, 0.5, 1.0};
        static constexpr double weight[] = {1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0};
        const double h = (to - from) / steps;
        Slope d{std::vector<double>(x.size()), std::vector<double>(s.size())};
        for (int i = 0; i < steps; ++i) {
            const std::vector<double> x_was = x;
            const std::vector<double> s_was = s;
            std::vector<double> xr = x;
            std::vector<double> sr = s;
            for (int r = 0; r < 4; ++r) {
                for (std::size_t k = 0; r > 0 && k < x.size(); ++k)
                    xr[k] = x_was[k] + share[r] * h * d.x[k];
                for (std::size_t k = 0; r > 0 && k < s.size(); ++k)
                    sr[k] = s_was[k] + share[r] * h * d.s[k];
                if (!(this->*slopes)(from + (i + share[r]) * h, xr, sr, d))
                    return false;
                for (std::size_t k = 0; k < x.size(); ++k)
                    x[k] += weight[r] * h * d.x[k];
                for (std::size_t k = 0; k < s.size(); ++k)
                    s[k] += weight[r] * h * d.s[k];
            }
        }
        return true;
    }

    // d/du up to the read. The state is only a few doubles from the surface here, so the
    // right-hand sides are read at the read, and the powers carried in by their exponent.
    bool by_the_read(double u, const std::vector<double> &, const std::vector<double> &sr,
                     Slope &d) {
        std::vector<double> at(x0_, x0_ + f_.size());
        for (std::size_t i = 0; i < at.size(); ++i)
            at[i] += (of_.w - of_.past) * f_[i];
        if (!integ_.flows(t_ + of_.w - of_.past, at.data(), d.x.data(), sr.data(), d.s.data()))
            return false;
        const double to = 4.0 / of_.p;
        const double dq = to * of_.w * std::pow(u, to - 1.0);
        const double carried = to * of_.w * u * u * u; // (q/w)^(p - 1)·dq
        for (double &v : d.x)
            v *= dq;
        for (std::size_t k = 0; k < d.s.size(); ++k)
            d.s[k] = of_.b[k] != 0.0 ? of_.still[k] * dq + (d.s[k] - of_.still[k]) * carried
                                     : d.s[k] * dq;
        return true;
    }

    // d/dlog(q) from the read on.
    bool by_the_flows(double log_q, const std::vector<double> &xr, const std::vector<double> &sr,
                      Slope &d) {
        const double q = std::exp(log_q);
        if (!integ_.flows(t_ + q - of_.past, xr.data(), d.x.data(), sr.data(), d.s.data()))
            return false;
        for (double &v : d.x)
            v *= q;
        for (double &v : d.s)
            v *= q;
        return true;
    }

    Integrator &integ_;
    double t_;
    const double *x0_;
    const std::vector<double> &f_;
    const Power &of_;
    double q_end_;
};

// How far apart the marches of `fine` and of the others are, for the worst of the entries
// `on`, as a part of what the entry moves by from `s`.
double apart(const std::vector<char> &on, const double *s, const std::vector<double> &fine,
             std::initializer_list<const std::vector<double> *> others) {
    double off = 0.0;
    for (std::size_t k = 0; k < on.size(); ++k) {
        if (!on[k] || fine[k] == s[k])
            continue;
        for (const std::vector<double> *other : others)
            off = std::max(off, std::fabs(fine[k] - (*other)[k]) / std::fabs(fine[k] - s[k]));
    }
    return off;
}

// A window of `q_end` past the surface. Two marches are made over it, with the powers read at
// two distances from the surface and the second in twice the steps, and a third with its
// reads between, so that two that agree by chance are not taken. Taken in `out` where they
// agree better than `best`, which is then how well they do.
void try_window(Integrator &integ, double t, const double *x, const std::vector<double> &f,
                const double *s, const Powers &powers, double q_end, int steps, double enough,
                double &best, Integrator::ColumnsOpening &out) {
    static constexpr std::size_t kApart = 4;
    Power far_read;
    Power near_read;
    std::vector<double> before;
    double last = std::numeric_limits<double>::infinity();
    // From the read furthest from the surface: the march has the least way to go from there,
    // and from each one nearer more, in as many steps.
    for (std::size_t j = 2; j + kApart < powers.size() && best > enough; ++j) {
        if (!powers.at(j, far_read) || !powers.at(j + kApart, near_read) ||
            !(q_end > 4.0 * far_read.w)) {
            before.clear();
            continue;
        }
        Window fine(integ, t, x, f, near_read, q_end);
        std::vector<double> at_end;
        if (!(fine.length() > 0.0) || !fine.run(2 * steps, s) || !fine.end(at_end) ||
            !all_finite(at_end)) {
            before.clear();
            continue;
        }
        const std::vector<double> was = std::exchange(before, fine.s);
        Window coarse(integ, t, x, f, far_read, q_end);
        if (was.empty() || !coarse.run(steps, s))
            continue;
        const double off = apart(powers.on, s, fine.s, {&coarse.s, &was});
        if (off < best) {
            best = off;
            out.window = fine.length();
            out.on = powers.on;
            out.at_end = std::move(at_end);
            out.at_start = out.at_end;
            for (std::size_t k = 0; k < powers.on.size(); ++k)
                out.at_start[k] = 2.0 * (fine.s[k] - s[k]) / out.window - out.at_end[k];
            out.x_end = fine.x;
            out.s_end = fine.s;
            out.s_start.assign(s, s + powers.on.size());
            out.powers = near_read.of;
            out.past = near_read.past;
        } else if (off > 2.0 * last) {
            return;
        }
        last = off;
    }
}

// The columns' first window past the surface: the longest over which the marches agree to a
// tenth of `agree`, or else the one where they agree best. The longer it is, the less is
// left of the power for the solver after it. False where none agrees to `agree` of what the
// columns move by.
bool open_window(Integrator &integ, double t, const double *x, const std::vector<double> &f,
                 const double *s, const Powers &powers, double agree,
                 Integrator::ColumnsOpening &out) {
    static constexpr int kSteps = 32;
    const double enough = 0.1 * agree;
    double best = agree;
    for (double q_end = powers.longest; best > enough; q_end /= 64.0) {
        // Half the steps do at most tolerances.
        for (int steps = kSteps / 2; steps <= kSteps && best > enough; steps *= 2)
            try_window(integ, t, x, f, s, powers, q_end, steps, enough, best, out);
        if (!(q_end > 256.0 * powers.nearest()))
            break;
    }
    return out.window > 0.0;
}

// How long the longest window may be, the shortest of them first: about 2^-16 of the time a species
// takes to move by its own size, and no more than that of the time itself, whose doubles the
// window has to be long beside. The fastest species is not always the one to go by: one that has
// all but decayed still does so fast, and its window is too short to read the surface in. And by
// the largest it is too long, late in a run, where a species counts the time.
std::vector<double> longest_windows(double t, const double *x, const std::vector<double> &f) {
    double x_scale = 0.0;
    double f_max = 0.0;
    double fastest = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < f.size(); ++i) {
        x_scale = std::max(x_scale, std::fabs(x[i]));
        f_max = std::max(f_max, std::fabs(f[i]));
        if (x[i] != 0.0 && f[i] != 0.0)
            fastest = std::min(fastest, std::fabs(x[i] / f[i]));
    }
    if (!(f_max > 0.0))
        return {};
    const double own = (x_scale > 0.0 ? x_scale : 1.0) / f_max;
    const double most = std::ldexp(t != 0.0 ? std::min(own, std::fabs(t)) : own, -16);
    // Powers of two, so that their halves stay exact when they are added to the time.
    const auto rounded = [](double w) { return std::exp2(std::floor(std::log2(w))); };
    std::vector<double> out;
    const double first = rounded(std::ldexp(fastest, -16));
    for (double one = first; one > 0.0 && one < rounded(most); one *= 256.0)
        out.push_back(one);
    out.push_back(rounded(most));
    return out;
}

// D8's refusal of a restart at (t, x) with these right-hand sides; null where they are finite.
std::exception_ptr refused(Host &host, double t, const double *x, const std::vector<double> &f,
                           const std::vector<double> &fs) {
    try {
        host.require_finite(t, x, f.data(), fs.data());
    } catch (...) {
        return std::current_exception();
    }
    return nullptr;
}

} // namespace

bool columns_opening(Integrator &integ, Host &host, double t, const double *x,
                     const std::vector<double> &f, const double *s, std::vector<double> &fs,
                     bool bend) {
    if (!all_finite(f) || !std::all_of(s, s + fs.size(), [](double v) { return std::isfinite(v); }))
        return true;
    // What the columns move by over the window is a small part of what they do over the
    // run, by the time of the first rows a twentieth or less, and an error in it counts
    // for as much less there.
    static constexpr double kAgree = 1e-4;
    static constexpr double kAgreeTolerances = 1e4;
    const double agree = std::min(kAgree, kAgreeTolerances * integ.relative_tolerance());
    Integrator::ColumnsOpening opening;
    std::optional<Powers> powers;
    bool opens = false;
    bool too_close = false;
    const auto look_over = [&](double longest) {
        powers.emplace(integ, t, x, f, s, fs, bend, longest);
        const bool found = powers->find();
        opens = found && open_window(integ, t, x, f, s, *powers, agree, opening);
        too_close = !found && powers->too_close();
        if (!found)
            powers.reset();
    };
    const auto is_the_integrators = [&] {
        return !powers || (!opens && all_finite(fs) && powers->slight());
    };
    const std::vector<double> windows = longest_windows(t, x, f);
    for (std::size_t i = 0; i < windows.size() && !opens; ++i)
        look_over(windows[i]);
    // Beside a species far faster than the one that crosses, or soon after 0, the state moves by no
    // more than a few doubles over any of those, or by none. Over 256 times as long it may move by
    // enough.
    if (!opens && (too_close || !is_the_integrators())) {
        const std::optional<Powers> before = powers;
        look_over(256.0 * windows.back());
        if (!opens && before)
            powers.emplace(*before);
    }
    if (is_the_integrators())
        return true;
    if (!all_finite(fs))
        opening.off = powers->nearest();
    // The refusal of a run that cannot leave this start is of the surface, where the
    // entries that grow are infinite.
    std::vector<double> on_it = fs;
    for (std::size_t k = 0; k < fs.size(); ++k)
        if (powers->grows(k))
            on_it[k] = std::copysign(std::numeric_limits<double>::infinity(), fs[k]);
    if (!opens || !integ.set_columns_opening(t, x, opening, refused(host, t, x, f, on_it))) {
        fs = std::move(on_it);
        return false;
    }
    for (std::size_t k = 0; k < fs.size(); ++k)
        if (opening.on[k])
            fs[k] = opening.at_start[k];
    return true;
}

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
    const std::exception_ptr refusal = refused(host, t, x, f, fs);
    if (refusal && integ.set_columns_start(t, x, s, start.data(), refusal))
        fs = std::move(start);
}

double move_onto_surface(Host &host, int surface, double t, const std::vector<int> &sp,
                         const std::vector<double> &gx, std::vector<double> &x) {
    double norm2 = 0.0;
    for (const double v : gx)
        norm2 += v * v;
    if (sp.empty() || !(norm2 > 0.0) || !std::isfinite(norm2))
        return std::numeric_limits<double>::quiet_NaN();
    double g = host.eval_root(surface, t, x.data());
    for (int step = 0; step < 2 && g != 0.0 && std::isfinite(g); ++step) {
        for (std::size_t k = 0; k < sp.size(); ++k)
            x[static_cast<std::size_t>(sp[k])] -= g * gx[k] / norm2;
        g = host.eval_root(surface, t, x.data());
    }
    return g;
}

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
        std::vector<double> xs(x, x + n);
        if (move_onto_surface(host, ss.surface, t, sp, gx, xs) != 0.0)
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

// Whether the surface's rate of change along the flows, `gdot` at the crossing, turns or changes by
// half within `dt` of it on either side.
static bool turns_within(Integrator &integ, Host &host, int surface, const Arrival &at, double gdot,
                         double dt) {
    const std::size_t n = at.x.size();
    const auto rate_at = [&](double h) {
        std::vector<double> x(n);
        for (std::size_t i = 0; i < n; ++i)
            x[i] = at.x[i] + h * at.f[i];
        std::vector<double> f(n, 0.0);
        integ.flows(at.t + h, x.data(), f.data());
        if (!all_finite(f))
            return std::numeric_limits<double>::quiet_NaN();
        std::vector<int> sp;
        std::vector<double> gx;
        double rate = 0.0;
        host.eval_root_grad(surface, at.t + h, x.data(), sp, gx, rate);
        for (std::size_t k = 0; k < sp.size(); ++k)
            rate += gx[k] * f[static_cast<std::size_t>(sp[k])];
        return rate;
    };
    const auto turned = [&](double rate) {
        return std::isfinite(rate) &&
               (rate * gdot <= 0.0 || std::fabs(rate - gdot) >= 0.5 * std::fabs(gdot));
    };
    return turned(rate_at(dt)) || turned(rate_at(-dt));
}

RootTauInfo compute_root_tau(Integrator &integ, Host &host, const HeldPlan &plan, int surface,
                             bool grazing_near_miss, const Arrival &at) {
    const double t = at.t;
    const double *x = at.x.data();
    const std::vector<double> &s_before = at.s;
    const int n = integ.size();
    const int nc = integ.columns();
    const HeldRoot &root = plan.roots[static_cast<std::size_t>(surface)];
    RootTauInfo out;
    out.surface = surface;
    out.reads_state = root.reads_state;
    out.grazing_near_miss = grazing_near_miss;
    out.tau.assign(static_cast<std::size_t>(nc), 0.0);
    if (host.lifted(surface)) {
        host.eval_root_grad(surface, t, x, out.sp, out.gx, out.gt);
        return out; // no column jumps there by more than the tolerances
    }
    for (const HeldRootSlot &sl : root.slots) {
        if (sl.in_rhs && sl.is_jump) {
            out.has_rhs_jump = true;
            break;
        }
    }
    host.eval_root_grad(surface, t, x, out.sp, out.gx, out.gt);
    std::vector<double> gp(static_cast<std::size_t>(nc), 0.0);
    host.columns().eval_root_gp(surface, t, x, gp);
    if (static_cast<int>(gp.size()) < nc)
        gp.resize(static_cast<std::size_t>(nc), 0.0);

    // Near-miss grazing dip (e.g. `graze_exact` undershooting by 1e-15): any
    // column whose numerator has a nonzero term moves the graze.
    if (grazing_near_miss) {
        out.grazing = true;
        for (int j = 0; j < nc; ++j) {
            const double *sj = s_before.data() + static_cast<std::size_t>(j) * n;
            const crossing::Sum num =
                sparse_dot_plus(out.sp, out.gx, sj, gp[static_cast<std::size_t>(j)]);
            if (num.terms > 0 && !crossing::zero_to_within_rounding(num))
                out.tau[static_cast<std::size_t>(j)] = std::numeric_limits<double>::quiet_NaN();
        }
        return out;
    }

    const crossing::Sum gdot =
        sparse_dot_plus_scaled(out.sp, out.gx, at.f, at.f_scale, at.f_terms, out.gt);
    const bool exact_graze = !std::isfinite(gdot.value) || !std::isfinite(gdot.scale) ||
                             crossing::zero_to_within_rounding(gdot);
    bool near_graze = exact_graze;

    const double tol_g = host.columns().root_tol_g(surface, x, out.sp, out.gx);
    if (!exact_graze && std::fabs(gdot.value) > 0.0) {
        out.sigma_t = tol_g / std::fabs(gdot.value);
        // #2055 comment 2 items 1 & 3: probe ġ along the old flow across ±δt
        // (one rest-band of location uncertainty) to catch both slightly
        // overshooting quadratic grazes (`graze_exact`) and cubic/higher-order
        // touches (`g ∝ (t - t*)³`) whose ġ vanishes inside the uncertainty
        // band, while staying invariant to linear/stiff transversal crossings.
        if (out.has_rhs_jump && tol_g > 0.0) {
            const double span_cap = (at.t_span > 0.0) ? (0.1 * at.t_span) : 0.1;
            const double dt_unc = std::min(held::kHeldRestBand * out.sigma_t, span_cap);
            near_graze = dt_unc > 0.0 && turns_within(integ, host, surface, at, gdot.value, dt_unc);
        }
    }

    out.grazing = near_graze;
    for (int j = 0; j < nc; ++j) {
        const double *sj = s_before.data() + static_cast<std::size_t>(j) * n;
        const crossing::Sum num =
            sparse_dot_plus(out.sp, out.gx, sj, gp[static_cast<std::size_t>(j)]);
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

void check_moved_surfaces(Integrator &integ, Host &host, const HeldPlan &plan, const Arrival &at,
                          const RootSettleInfo &info, const std::map<int, RootTauInfo> &hit_taus,
                          const std::function<double(int, bool &)> &driving_tau,
                          std::vector<int> &at_a_tie) {
    for (const int r : info.moved_off) {
        const auto hit = hit_taus.find(r);
        if (hit == hit_taus.end() || !hit->second.has_rhs_jump)
            continue;
        for (int j = 0; j < integ.columns(); ++j) {
            bool ambiguous = false;
            driving_tau(j, ambiguous);
            if (ambiguous)
                add_unique(at_a_tie, j);
        }
    }
    for (const int r : info.moved_onto) {
        const RootTauInfo rti =
            compute_root_tau(integ, host, plan, r, /*grazing_near_miss=*/false, at);
        if (!rti.has_rhs_jump)
            continue;
        for (int j = 0; j < integ.columns(); ++j) {
            const double tau = rti.tau[static_cast<std::size_t>(j)];
            bool ambiguous = false;
            const double driving = driving_tau(j, ambiguous);
            // The two are read where the run stands, a few roundings off the
            // boundary, so they agree to that and not to the bit.
            const double off =
                host.columns().event_jump_rel_tol() * (std::fabs(tau) + std::fabs(driving));
            if (rti.grazing ? !std::isfinite(tau) : !(std::fabs(tau - driving) <= off))
                add_unique(at_a_tie, j);
        }
    }
}

} // namespace bngsim::held
