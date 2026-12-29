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
// the one before, down to the last of these, a share of the time or of what is left, the larger.
constexpr double kFirstLook = 0x1p-12;
constexpr double kCloser = 0.0625;
constexpr double kLeastLook = 0x1p-40;
// The longest first step, of what is left of the run, and the shortest, of the time, where the
// flows grow: the solver goes on from there in steps that round the time past the instant.
constexpr double kLongestStep = 0x1p-24;
constexpr double kShortestStep = 0x1p-32;

// What an entry moves by from one look to the next, over what it moved by before, is 1 for a
// logarithm of the time since and 16 for 1 over it. It tends to a number where that is less than
// this part of 1, and grows with a finite integral where it is less than this part of 16.
constexpr double kShort = 0.9375;

// How close two limits have to be, of the largest value read or of what would double the state or
// the column over what is left of the run.
constexpr double kLimitAgrees = 1e-6;

// What an entry with no value at the instant is at each look, closer than the one before.
struct Entry {
    std::size_t at;
    bool of_a_column;
    double largest; // of its values, what would double what it moves over the run, and
                    // (kLimitAgrees of) the biggest flow beside it, whose rounding it may be
    std::vector<double> seen;
    double limit = 0.0;
    double off = std::numeric_limits<double>::infinity(); // how far the last two limits are apart
    bool grows = false;
    double ratio = 0.0; // of the last two moves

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
        ratio = std::fabs(now) <= same && std::fabs(before) <= same ? 0.0 : now / before;
        grows = std::fabs(ratio) >= kShort && std::fabs(ratio) < kShort / kCloser;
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
    }

    // The integral of one that grows from the instant to the end of step `k`, as a power of the
    // time from each look to the one before it, and to the instant as from the last.
    double adds_up_to(std::size_t k, const std::vector<FirstStep> &steps) const {
        double sum = 0.0;
        for (std::size_t j = steps.size() - 1;; --j) {
            const double at = steps[j].h * seen[j];
            const double ratio = seen[j] / seen[j - 1];
            const double power = ratio > 0.0 ? std::log(ratio) / std::log(kCloser) : 0.0;
            if (j + 1 == steps.size())
                sum = at / (1.0 + power);
            if (j == k)
                return sum;
            sum += (steps[j - 1].h * seen[j - 1] - at) / (1.0 + power);
        }
    }
};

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
    const double least = kLeastLook * std::max(std::fabs(t), span);
    // Each a power of two, so that the time past `t` is exact and so is the ratio of two looks.
    for (double h = std::exp2(std::floor(std::log2(kFirstLook * span))); h >= least; h *= kCloser) {
        const double later = (t + h) - t;
        if (!(later > 0.0))
            break;
        if (!ahead.go(later)) {
            if (steps.empty())
                continue; // longer than the fastest thing here lets the stages be found
            break;
        }
        for (Entry &e : entries) {
            const std::vector<double> &from = e.of_a_column ? ahead.fs() : ahead.f();
            e.note(from[e.at], largest_of(&from[e.at - e.at % f.size()], f.size()));
        }
        steps.push_back({later, ahead.x(), ahead.s()});
    }
    if (steps.empty())
        return steps;
    bool grows = false;
    for (const Entry &e : entries) {
        double &to = e.of_a_column ? (*fs)[e.at] : f[e.at];
        if (e.off <= kLimitAgrees * e.largest) {
            to = e.limit;
        } else if (e.grows && to_start) {
            to = 0.0;
            grows = true;
            for (std::size_t k = 2; k < steps.size(); ++k)
                (e.of_a_column ? steps[k].s : steps[k].x)[e.at] =
                    (e.of_a_column ? s : x)[e.at] + e.adds_up_to(k, steps);
        }
    }
    // A flow that is the difference of two that grow is lost in their rounding the closer it is
    // read, and the solver keeps the slope it starts with, so the step is as long as it may be. The
    // integral of one that grows is best from close by.
    const std::size_t last = steps.size() - 1;
    std::size_t best = grows ? 2 : 0;
    const auto good = [&](std::size_t k) {
        return grows ? k == last || steps[k + 1].h < kShortestStep * std::fabs(t)
                     : steps[k].h <= kLongestStep * span;
    };
    while (best < last && !good(best))
        ++best;
    if (best == last)
        return {std::move(steps[last])};
    return {std::move(steps[best]), std::move(steps[last])};
}

} // namespace bngsim::held
