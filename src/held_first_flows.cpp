// Where a held run goes from an instant whose own flows do not say. See held_first_flows.hpp.

#include "held_first_flows.hpp"

#include "held_settle.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace bngsim::held {

namespace {

// How many times the stages of a step are taken again: as they come, and then from what the last
// rounds, so many of them, say the next ones will come to.
constexpr int kPlainRounds = 30;
constexpr int kRounds = 100;
constexpr std::size_t kRemembered = 6;
// When they are the same: each to this part of itself, and later to this part of the largest beside
// it, and of the change in what it started from that is rounding.
constexpr double kSame = 1e-13;
constexpr double kSameLater = 1e-11;
constexpr double kRounding = 1e-13;

// The looks: the first at this share of what is left of the run or less, and each at a sixteenth of
// the one before, down to the last of these, a share of the time or of what is left, the larger,
// and on past it, to that share of it again, for a flow that does not tend to a number yet.
constexpr double kFirstLook = 0x1p-12;
constexpr double kCloser = 0.0625;
constexpr double kLeastLook = 0x1p-40;
// The longest first step, of what is left of the run. Where a flow grows it is as long as this part
// of the time, or of kFirstLook of what is left: the solver goes on from there in steps that round
// the time past the instant.
constexpr double kLongestStep = 0x1p-18;
constexpr double kStepOfTime = 0x1p-28;

// How close the end of a first step has to be to where the same stretch taken in two leads: each
// species to this part of itself, and each entry of a column to this part of the column's largest.
constexpr double kStepAgrees = 1e-10;

// What an entry moves by from one look to the next, over what it moved by before, is 1 for a
// logarithm of the time since and 16 for 1 over it. It tends to a number where that is less than
// this part of 1, and grows with a finite integral where it is less than this part of 16.
constexpr double kShort = 0.9375;

// How close two limits have to be, of the largest value read or of what would double the state or
// the column over what is left of the run.
constexpr double kLimitAgrees = 1e-6;

// Where a flow grows: how many looks what it has added up to is worked out from, how closely that
// has to be known, of the state or the column or of what the flow adds over the run, and when
// another round leaves it as it was.
constexpr std::size_t kLooks = 6;
constexpr double kAddsUpTo = 1e-7;
constexpr double kAddsSame = 1e-12;

// What an entry with no value at the instant is at each look, closer than the one before.
struct Entry {
    std::size_t at;
    bool of_a_column;
    double largest; // of its values, what would double what it moves over the run, and
                    // (kLimitAgrees of) the biggest flow beside it, whose rounding it may be
    std::vector<double> seen;
    std::vector<double> ratios; // of each two moves
    double limit = 0.0;
    double off = std::numeric_limits<double>::infinity(); // how far the last two limits are apart
    bool tends = false;                                   // to `limit`, by the looks up to that one
    // Of one that grows: what it is times the time since, at the first look and at each step.
    double at_first_look = 0.0;
    std::vector<double> times_u;

    // `biggest`: of the state's flows, or of the column's, there.
    void note(double v, double biggest) {
        seen.push_back(v);
        const std::size_t looks = seen.size();
        largest = std::max({largest, std::fabs(v), kLimitAgrees * biggest});
        if (looks < 3)
            return;
        const double before = seen[looks - 2] - seen[looks - 3];
        const double now = v - seen[looks - 2];
        const double same = kLimitAgrees * largest;
        // Moves too small to matter may be rounding, which grows toward the instant.
        const double ratio =
            std::fabs(now) <= same && std::fabs(before) <= same ? 0.0 : now / before;
        ratios.push_back(ratio);
        if (!(std::fabs(ratio) < kShort))
            return;
        // Each move is the same part of the one before for a power of the time, so all those still
        // to come add up to this.
        const double next = v + now * ratio / (1.0 - ratio);
        const double apart = looks > 3 ? std::fabs(next - limit) : off;
        if (looks > 3 && apart > off)
            return; // the rounding of so close a look
        limit = next;
        off = apart;
        tends = off <= same;
    }

    // Whether its integral from the instant is finite, by the last few looks: one of them may be
    // out by the rounding of a state that is not 0 there.
    bool adds_up() const {
        return ratios.size() > 2 && std::all_of(ratios.end() - 3, ratios.end(), [](double r) {
                   return std::fabs(r) < kShort / kCloser;
               });
    }
};

// ── What an entry that grows adds up to ──
//
// With u the time since the instant, a rate that grows there is a sum of powers of u, such as
// u^(b-1) + c*u^(2b-1) + ... for a drug whose shape is b, and a column's has their logarithms. So u
// times it is one, and what it has added up to by u is that sum with each power over its exponent.
// From one look to the next each power falls by a factor of its own, so the looks alone give it.

struct Sum {
    double value = 0.0;
    double off = std::numeric_limits<double>::infinity(); // about how far it may be out
};

// What an entry has added up to by look `k`, from `g`, u times it at each look. `z`: the factors
// its powers fall by, one twice where its logarithm is there too. Newton's interpolation over them
// of z^k over the exponent, up to its smallest term.
Sum added_up(std::vector<double> g, const std::vector<double> &z, std::size_t k) {
    const double one = std::log(kCloser);
    const double power = static_cast<double>(k);
    std::vector<double> part(g.size());
    for (std::size_t i = 0; i < g.size(); ++i)
        part[i] = std::pow(z[i], power) * one / std::log(z[i]);
    Sum out;
    double sum = part[0] * g[0];
    for (std::size_t o = 1; o < g.size(); ++o) {
        for (std::size_t i = 0; i + o < g.size(); ++i) {
            g[i] = g[i + 1] - z[o - 1] * g[i];
            part[i] = z[i + o] != z[i] ? (part[i + 1] - part[i]) / (z[i + o] - z[i])
                                       : std::pow(z[i], power - 1.0) * one / std::log(z[i]) *
                                             (power - 1.0 / std::log(z[i]));
        }
        const double term = part[0] * g[0];
        sum += term;
        if (std::fabs(term) < out.off)
            out = {sum, std::fabs(term)};
    }
    return out;
}

// The factor by which the first power of `g` falls: what the ratio of two looks tends to, off by as
// many powers of that same factor as there are looks. Not a number where it is not found.
double falls_by(const std::vector<double> &g) {
    double z = g[1] / g[0];
    for (int round = 0; round < kRounds; ++round) {
        std::vector<double> ratio(g.size() - 1);
        for (std::size_t i = 0; i < ratio.size(); ++i)
            ratio[i] = g[i + 1] / g[i];
        double best = ratio[0];
        double off = std::numeric_limits<double>::infinity();
        double by = z;
        for (std::size_t o = 1; o < ratio.size(); ++o, by *= z) {
            const double last = ratio[0];
            for (std::size_t i = 0; i + o < ratio.size(); ++i)
                ratio[i] = (ratio[i + 1] - by * ratio[i]) / (1.0 - by);
            if (std::fabs(ratio[0] - last) < off) {
                off = std::fabs(ratio[0] - last);
                best = ratio[0];
            }
        }
        if (!(best > 0.0 && best < 1.0))
            break;
        if (std::fabs(best - z) <= kSame * z)
            return best;
        z = best;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

// What the entry `e` has added up to by step `k`: with the powers of `z`, or with a logarithm
// beside each, whichever settles.
Sum added_up(const Entry &e, double z, std::size_t k) {
    std::vector<double> plain;
    std::vector<double> with_log;
    for (std::size_t i = 0; i < e.times_u.size(); ++i) {
        plain.push_back(std::pow(z, static_cast<double>(i + 1)));
        with_log.push_back(std::pow(z, static_cast<double>(i / 2 + 1)));
    }
    const Sum a = added_up(e.times_u, plain, k);
    const Sum b = added_up(e.times_u, with_log, k);
    return b.off < a.off ? b : a;
}

// The largest of the `n` values at `v` that have one.
double largest_of(const double *v, std::size_t n) {
    double out = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        out = std::isfinite(v[i]) ? std::max(out, std::fabs(v[i])) : out;
    return out;
}

// Puts in place of each flow that has no value at (t, x) what it is with every species a little off
// where it is, up or down: a first guess, for where its own flow is what fills an empty pool.
void guess(Integrator &integ, double t, const double *x, std::vector<double> &f) {
    const double scale = largest_of(x, f.size());
    const double off = kLeastLook * (scale > 0.0 ? scale : 1.0);
    std::vector<double> near_x(f.size());
    std::vector<double> there(f.size());
    for (const double by : {off, -off}) {
        for (std::size_t i = 0; i < f.size(); ++i)
            near_x[i] = x[i] + by;
        integ.flows(t, near_x.data(), there.data());
        for (std::size_t i = 0; i < f.size(); ++i)
            if (!std::isfinite(f[i]))
                f[i] = there[i];
    }
    for (double &v : f)
        if (!std::isfinite(v))
            v = 0.0;
}

// Finds the x that a round takes to itself, from what the last rounds did to theirs (Anderson's
// method): of all the sums of their moves, the one that leaves the least of the round's own change.
class Rounds {
  public:
    // The next `x`, after a round that changes this one by `change`, whose entries count by
    // `weight`.
    void next(std::vector<double> &x, const std::vector<double> &change,
              const std::vector<double> &weight) {
        const std::size_t n = x.size();
        if (!x_.empty()) {
            moved_.emplace_back(n);
            changed_.emplace_back(n);
            for (std::size_t i = 0; i < n; ++i) {
                changed_.back()[i] = change[i] - change_[i];
                moved_.back()[i] = x[i] - x_[i] + changed_.back()[i];
            }
            if (moved_.size() > kRemembered) {
                moved_.erase(moved_.begin());
                changed_.erase(changed_.begin());
            }
        }
        x_ = x;
        change_ = change;
        std::vector<double> left = change;
        for (std::size_t i = 0; i < n; ++i)
            x[i] += change[i];
        const auto along = [&](const std::vector<double> &a, const std::vector<double> &b) {
            double sum = 0.0;
            for (std::size_t i = 0; i < n; ++i)
                sum += (weight[i] * a[i]) * (weight[i] * b[i]);
            return sum;
        };
        const auto take = [n](std::vector<double> &from, double part,
                              const std::vector<double> &what) {
            for (std::size_t i = 0; i < n; ++i)
                from[i] -= part * what[i];
        };
        std::vector<std::vector<double>> moved = moved_;
        std::vector<std::vector<double>> changed = changed_;
        std::vector<double> size(moved.size(), 0.0);
        for (std::size_t j = moved.size(); j-- > 0;) { // the latest first
            const double whole = along(changed[j], changed[j]);
            for (std::size_t k = j + 1; k < moved.size(); ++k) {
                if (!(size[k] > 0.0))
                    continue;
                const double part = along(changed[j], changed[k]) / size[k];
                take(changed[j], part, changed[k]);
                take(moved[j], part, moved[k]);
            }
            const double own = along(changed[j], changed[j]);
            if (!(own > std::numeric_limits<double>::epsilon() * whole))
                continue; // no more than the rounding of the others
            size[j] = own;
            const double part = along(left, changed[j]) / own;
            take(left, part, changed[j]);
            take(x, part, moved[j]);
        }
    }

  private:
    std::vector<double> x_, change_; // the last round's
    std::vector<std::vector<double>> moved_, changed_;
};

// Whether step `one` from `t` follows the run, and its columns, as closely as it is to: where
// `closer`, a step of a sixteenth of it, and then one over the rest lead to the same.
bool follows(Integrator &integ, double t, const FirstStep &one, const FirstStep &closer) {
    const std::size_t n = one.x.size();
    const double *s = closer.s.empty() ? nullptr : closer.s.data();
    std::vector<double> f(n);
    std::vector<double> fs(closer.s.size());
    integ.flows(t + closer.h, closer.x.data(), f.data(), s, s != nullptr ? fs.data() : nullptr);
    if (!all_finite(f) || !all_finite(fs))
        return false;
    StepAhead rest(integ, t + closer.h, closer.x.data(), s, std::move(f), std::move(fs));
    if (!rest.go(one.h - closer.h))
        return false;
    for (std::size_t i = 0; i < n; ++i)
        if (!(std::fabs(rest.x()[i] - one.x[i]) <= kStepAgrees * std::fabs(one.x[i])))
            return false;
    for (std::size_t i = 0; i < one.s.size(); ++i)
        if (!(std::fabs(rest.s()[i] - one.s[i]) <= kStepAgrees * largest_of(&one.s[i - i % n], n)))
            return false;
    return true;
}

// Whether one of `entries` has a value at the state `x` at `later`, past the instant: then it is
// the time that takes it from there.
bool by_time(Integrator &integ, double later, const double *x, const double *s,
             const std::vector<Entry> &entries, std::vector<double> f, std::vector<double> fs) {
    const bool cols = !fs.empty();
    integ.flows(later, x, f.data(), cols ? s : nullptr, cols ? fs.data() : nullptr);
    return std::any_of(entries.begin(), entries.end(), [&](const Entry &e) {
        return std::isfinite((e.of_a_column ? fs : f)[e.at]);
    });
}

// Puts what each of `growing` has added up to in the ends of `steps`. A rate can hang on that
// itself, as on the drug still to be released, so it is taken again until it stays the same.
// Whether all are known closely enough.
bool add_up(Integrator &integ, double t, const double *x, const double *s,
            std::vector<Entry> &growing, std::vector<FirstStep> &steps) {
    const std::size_t n = steps.front().x.size();
    std::vector<double> f(n);
    std::vector<double> fs(steps.front().s.size());
    for (int round = 0; round < kRounds; ++round) {
        for (Entry &e : growing)
            e.times_u.clear();
        for (const FirstStep &step : steps) {
            integ.flows(t + step.h, step.x.data(), f.data(), s != nullptr ? step.s.data() : nullptr,
                        s != nullptr ? fs.data() : nullptr);
            for (Entry &e : growing)
                e.times_u.push_back(step.h * (e.of_a_column ? fs : f)[e.at]);
        }
        bool same = true;
        bool close = true;
        for (const Entry &e : growing) {
            // A column's falls as its species' own does, and that one has no logarithm to blur it.
            const auto own = std::find_if(growing.begin(), growing.end(), [&](const Entry &o) {
                return !o.of_a_column && o.at == e.at % n;
            });
            const double z = falls_by((own != growing.end() ? *own : e).times_u);
            const double from = (e.of_a_column ? s : x)[e.at];
            // What it adds by the end of the run, if it goes on as it begins, or what is there.
            const double run = std::pow(z, std::log(kFirstLook) / std::log(kCloser));
            const double size = std::max(std::fabs(from), std::fabs(e.at_first_look) / run);
            for (std::size_t k = 0; k < steps.size(); ++k) {
                const Sum sum = added_up(e, z, k);
                double &to = (e.of_a_column ? steps[k].s : steps[k].x)[e.at];
                same = same && std::fabs(from + sum.value - to) <= kAddsSame * size;
                close = close && sum.off <= kAddsUpTo * size;
                to = from + sum.value;
            }
        }
        if (same)
            return close;
    }
    return false;
}

} // namespace

StepAhead::StepAhead(Integrator &integ, double t, const double *x, const double *s,
                     std::vector<double> f, std::vector<double> fs)
    : integ_(integ), t_(t), x0_(x), s0_(s), f_(3, std::move(f)), fs_(3, std::move(fs)),
      x_(f_[0].size()), s_(fs_[0].size()) {}

bool StepAhead::go(double h) {
    static const double r = std::sqrt(6.0);
    static const double at[] = {(4.0 - r) / 10.0, (4.0 + r) / 10.0, 1.0};
    static const double part[][3] = {
        {(88.0 - 7.0 * r) / 360.0, (296.0 - 169.0 * r) / 1800.0, (-2.0 + 3.0 * r) / 225.0},
        {(296.0 + 169.0 * r) / 1800.0, (88.0 + 7.0 * r) / 360.0, (-2.0 - 3.0 * r) / 225.0},
        {(16.0 - r) / 36.0, (16.0 + r) / 36.0, 1.0 / 9.0}};
    const auto move = [h](const double *from, const std::vector<std::vector<double>> &by,
                          const double *parts, std::vector<double> &to) {
        for (std::size_t i = 0; i < to.size(); ++i)
            to[i] = from[i] + h * (parts[0] * by[0][i] + parts[1] * by[1][i] + parts[2] * by[2][i]);
    };
    std::vector<std::vector<double>> f(3, std::vector<double>(x_.size()));
    std::vector<std::vector<double>> fs(3, std::vector<double>(s_.size()));
    // What a round changes the flows held by, and how much each entry of that counts: as a part of
    // itself, for a pool far down a row fills by a tiny part of what the first does, and later as a
    // part of the largest beside it, for one that is the difference of two may be nothing but their
    // rounding.
    const std::size_t each = x_.size() + s_.size();
    std::vector<double> change(3 * each);
    std::vector<double> weight(3 * each);
    std::vector<double> held(3 * each);
    const std::vector<std::vector<double>> f_first = f_;
    const std::vector<std::vector<double>> fs_first = fs_;
    Rounds rounds;
    for (int round = 0; round < kRounds; ++round) {
        for (int k = 0; k < 3; ++k) {
            move(x0_, f_, part[k], x_);
            if (!s_.empty())
                move(s0_, fs_, part[k], s_);
            integ_.flows(t_ + at[k] * h, x_.data(), f[k].data(), s_.empty() ? nullptr : s_.data(),
                         s_.empty() ? nullptr : fs[k].data());
        }
        const bool plain = round < kPlainRounds;
        bool same = true;
        const auto compare = [&](const std::vector<double> &got, const std::vector<double> &had,
                                 const double *from, std::size_t to) {
            double largest = 0.0;
            for (std::size_t i = 0; i < got.size(); ++i) {
                if (i % x_.size() == 0)
                    largest = largest_of(&got[i], x_.size()) +
                              largest_of(from + i, x_.size()) * kRounding / (kSameLater * h);
                const double size =
                    plain ? std::max(std::fabs(got[i]), std::fabs(had[i])) : largest;
                const bool finite = std::isfinite(got[i]);
                held[to + i] = had[i];
                change[to + i] = finite ? got[i] - had[i] : 0.0;
                weight[to + i] = size > 0.0 && std::isfinite(size) ? 1.0 / size : 0.0;
                same = same && finite &&
                       std::fabs(change[to + i]) * weight[to + i] <= (plain ? kSame : kSameLater);
            }
        };
        const auto put = [&](std::vector<double> &to, std::size_t from) {
            std::copy_n(held.begin() + static_cast<std::ptrdiff_t>(from), to.size(), to.begin());
        };
        for (std::size_t k = 0; k < 3; ++k) {
            compare(f[k], f_[k], x0_, k * each);
            compare(fs[k], fs_[k], s0_, k * each + x_.size());
        }
        if (same)
            return true;
        // Two pools that share an uptake can go to and fro between the rounds, further each time.
        // Then it begins again.
        if (round + 1 == kPlainRounds) {
            f_ = f_first;
            fs_ = fs_first;
            continue;
        }
        if (plain)
            std::transform(held.begin(), held.end(), change.begin(), held.begin(), std::plus<>());
        else
            rounds.next(held, change, weight);
        for (std::size_t k = 0; k < 3; ++k) {
            put(f_[k], k * each);
            put(fs_[k], k * each + x_.size());
        }
    }
    f_ = f_first;
    fs_ = fs_first;
    return false;
}

std::vector<FirstStep> read_first_flows(Integrator &integ, double t, double span, const double *x,
                                        const double *s, bool to_start, std::vector<double> &f,
                                        std::vector<double> *fs) {
    if (!(span > 0.0))
        return {}; // at the run's last row nothing is past the instant
    const bool cols = s != nullptr && fs != nullptr;
    std::vector<Entry> entries;
    for (std::size_t i = 0; i < f.size(); ++i)
        if (!std::isfinite(f[i]))
            entries.push_back(Entry{i, false, std::fabs(x[i]) / span});
    std::vector<double> first = f;
    std::vector<double> first_s;
    guess(integ, t, x, first);
    if (cols) {
        first_s = *fs;
        for (std::size_t k = 0; k < fs->size(); ++k) {
            // A derivative of a power may be written to give 0 where the power has no value.
            if (std::isfinite((*fs)[k]) && std::isfinite(f[k % f.size()]))
                continue;
            (*fs)[k] = std::numeric_limits<double>::quiet_NaN();
            const double size = largest_of(s + (k - k % f.size()), f.size());
            entries.push_back(Entry{k, true, size / span});
            first_s[k] = 0.0;
        }
    }
    StepAhead ahead(integ, t, x, cols ? s : nullptr, std::move(first), std::move(first_s));
    std::vector<FirstStep> steps;
    // One look `h` past the instant. Whether there was one.
    const auto look = [&](double h) {
        if (!ahead.go(h))
            return false;
        steps.push_back({h, ahead.x(), ahead.s()});
        return true;
    };
    // Each a power of two, so that the time past `t` is exact and so is the ratio of two looks.
    double h = std::exp2(std::floor(std::log2(kFirstLook * span)));
    // A look has to be told from the instant: by the time, where that is what takes an entry from
    // there, whose doubles are the further apart the later it is, and else by the state.
    const double late = by_time(integ, t + h, x, s, entries, f, cols ? *fs : std::vector<double>())
                            ? std::fabs(t)
                            : 0.0;
    const double least = kLeastLook * std::max(late, span);
    const double shortest = kLeastLook * least;
    const auto all_tend = [&] {
        return std::all_of(entries.begin(), entries.end(), [](const Entry &e) { return e.tends; });
    };
    for (; h >= least || (h >= shortest && !all_tend()); h *= kCloser) {
        if (!look(h)) {
            if (steps.empty())
                continue; // longer than the fastest thing here lets the stages be found
            break;
        }
        for (Entry &e : entries) {
            const std::vector<double> &from = e.of_a_column ? ahead.fs() : ahead.f();
            e.note(from[e.at], largest_of(&from[e.at - e.at % f.size()], f.size()));
        }
    }
    if (steps.empty())
        return steps;
    std::vector<Entry> growing;
    for (Entry &e : entries) {
        double &to = e.of_a_column ? (*fs)[e.at] : f[e.at];
        if (e.tends) {
            to = e.limit;
        } else if (to_start && e.adds_up()) {
            e.at_first_look = steps.front().h * e.seen.front();
            growing.push_back(std::move(e));
        }
    }
    const double longest = kLongestStep * span;
    if (growing.empty()) {
        // A flow that is the difference of two that grow is lost in their rounding the closer it
        // is read, and the solver keeps the slope it starts with, so the step is as long as it may
        // be: on a long run the first looks can all be too long.
        std::size_t best = 0;
        const auto one_closer = [&] {
            for (; steps.size() < best + 2; h *= kCloser)
                if (h < shortest || !look(h))
                    return false;
            return true;
        };
        while (one_closer() &&
               !(steps[best].h <= longest && follows(integ, t, steps[best], steps[best + 1])))
            ++best;
        steps.erase(steps.begin(), steps.begin() + static_cast<std::ptrdiff_t>(best));
        return steps;
    }
    // Looks of their own, the first of them no further off than it takes to tell the last from the
    // instant. How far that is for the state shows by trying, and the time's is far enough.
    const auto at_most = [&](double scale) {
        return std::min(longest, kStepOfTime * std::max(scale, kFirstLook * span));
    };
    const double furthest = at_most(std::fabs(t));
    h = at_most(late);
    for (;; h = std::min(furthest, h / kCloser)) {
        steps.clear();
        double one = std::exp2(std::floor(std::log2(h)));
        for (; steps.size() < kLooks && look(one); one *= kCloser) {
        }
        if (steps.size() == kLooks && add_up(integ, t, x, cols ? s : nullptr, growing, steps)) {
            for (const Entry &e : growing)
                (e.of_a_column ? *fs : f)[e.at] = 0.0;
            return steps;
        }
        if (h >= furthest)
            return {};
    }
}

} // namespace bngsim::held
