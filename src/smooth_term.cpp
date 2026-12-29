// The bounds of a function of the time over a stretch of it, by interval arithmetic, and the
// moves found from them. Described in src/smooth_term.hpp and python/bngsim/_smooth_terms.py.

#include "smooth_term.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace bngsim {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kPi = 3.14159265358979323846;
constexpr Range kZero{0.0, 0.0}, kOne{1.0, 1.0}, kAny{-kInf, kInf};

// What an operation reads: a view of the ranges at its places.
struct Args {
    const Range *all;
    const int *reads;
    int count;
    const Range &operator[](int i) const { return all[reads[i]]; }
};

// ─── The bounds of an operation, from the bounds of what it reads ─────────────

// A value with no bounds (a NaN) can be any at all.
Range tidy(double lo, double hi) { return std::isnan(lo) || std::isnan(hi) ? kAny : Range{lo, hi}; }

bool exact(const Range &a) { return a.lo == a.hi; }

Range neg(const Range &a) { return {-a.hi, -a.lo}; }
Range add(const Range &a, const Range &b) { return tidy(a.lo + b.lo, a.hi + b.hi); }
Range sub(const Range &a, const Range &b) { return tidy(a.lo - b.hi, a.hi - b.lo); }

Range hull(double p, double q, double r, double s) {
    double lo = kInf, hi = -kInf;
    for (double v : {p, q, r, s}) {
        v = std::isnan(v) ? 0.0 : v; // 0·inf
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    return {lo, hi};
}

Range mul(const Range &a, const Range &b) {
    return hull(a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi);
}

Range reciprocal(const Range &b) {
    if (b.lo <= 0.0 && b.hi >= 0.0) {
        return {b.lo < 0.0 ? -kInf : 1.0 / b.hi, b.hi > 0.0 ? kInf : 1.0 / b.lo};
    }
    return {1.0 / b.hi, 1.0 / b.lo};
}

Range div(const Range &a, const Range &b) { return mul(a, reciprocal(b)); }

template <class F> Range rising(const Range &a, F f) { return tidy(f(a.lo), f(a.hi)); }

template <class F> Range falling(const Range &a, F f) { return tidy(f(a.hi), f(a.lo)); }

// A rising function of [least, most], read at the nearest end outside it.
template <class F> Range rising_on(const Range &a, double least, double most, F f) {
    return rising(a, [&](double x) { return f(std::clamp(x, least, most)); });
}

// A function of the absolute value, which rises with it.
template <class F> Range even(const Range &a, F f) {
    const double x = std::fabs(a.lo), y = std::fabs(a.hi);
    const bool over = a.lo <= 0.0 && a.hi >= 0.0;
    return tidy(f(over ? 0.0 : std::min(x, y)), f(std::max(x, y)));
}

Range square(const Range &a) {
    return even(a, [](double x) { return x * x; });
}
Range log_of(const Range &a) {
    return rising_on(a, 0.0, kInf, [](double x) { return std::log(x); });
}
Range sqrt_of(const Range &a) {
    return rising_on(a, 0.0, kInf, [](double x) { return std::sqrt(x); });
}

Range power(const Range &a, const Range &b) {
    if (exact(b) && b.lo == std::floor(b.lo) && std::isfinite(b.lo)) {
        const double n = b.lo;
        if (n < 0.0) {
            return reciprocal(power(a, neg(b)));
        }
        const auto to_n = [n](double x) {
            return n == 1.0 ? x : n == 2.0 ? x * x : std::pow(x, n);
        };
        return std::fmod(n, 2.0) == 0.0 ? even(a, to_n) : rising(a, to_n);
    }
    const double lo = std::max(a.lo, 0.0), hi = std::max(a.hi, 0.0);
    return hull(std::pow(lo, b.lo), std::pow(lo, b.hi), std::pow(hi, b.lo), std::pow(hi, b.hi));
}

// cos(a - shift): 1 at each whole turn past `shift`, and -1 half way.
Range cos_of(const Range &a, double shift = 0.0) {
    const double lo = a.lo - shift, hi = a.hi - shift, turn = 2.0 * kPi;
    if (!std::isfinite(lo) || !std::isfinite(hi)) {
        return {-1.0, 1.0};
    }
    const auto meets = [&](double at) {
        return std::floor((hi - at) / turn) >= std::ceil((lo - at) / turn);
    };
    const double p = std::cos(lo), q = std::cos(hi);
    return {meets(kPi) ? -1.0 : std::min(p, q), meets(0.0) ? 1.0 : std::max(p, q)};
}
Range sin_of(const Range &a) { return cos_of(a, 0.5 * kPi); }

// Whether `a` stays between two multiples of `by`, where `a mod by` is a line.
bool in_one_turn(const Range &a, const Range &by) {
    return exact(by) && by.lo != 0.0 && std::trunc(a.lo / by.lo) == std::trunc(a.hi / by.lo);
}

Range mod(const Range &a, const Range &b) {
    if (in_one_turn(a, b)) {
        // As the engine reads it.
        const double p = std::fmod(a.lo, b.lo), q = std::fmod(a.hi, b.lo);
        return tidy(std::min(p, q), std::max(p, q));
    }
    const double most = std::max(std::fabs(b.lo), std::fabs(b.hi));
    return tidy(a.lo >= 0.0 ? 0.0 : -most, a.hi <= 0.0 ? 0.0 : most);
}

double sign_of(double x) { return x > 0.0 ? 1.0 : x < 0.0 ? -1.0 : 0.0; }
double rounded(double x) { return std::copysign(std::floor(std::fabs(x) + 0.5), x); }

// To n digits, as ExprTk counts them: whole, from 0 to 16. That is within half of the last one.
Range round_to(const Range &a, const Range &n) {
    const auto scale = [](double digits) {
        return std::pow(10.0, std::clamp(std::floor(digits), 0.0, 16.0));
    };
    const double fewest = scale(n.lo);
    if (fewest == scale(n.hi)) {
        return rising(a, [fewest](double x) { return rounded(x * fewest) / fewest; });
    }
    return tidy(a.lo - 0.5 / fewest, a.hi + 0.5 / fewest);
}

// A condition is 1 where it holds and 0 where it does not.
Range truth(bool certain, bool possible) { return {certain ? 1.0 : 0.0, possible ? 1.0 : 0.0}; }
bool certain(const Range &a) { return a.lo > 0.0 || a.hi < 0.0; }
bool possible(const Range &a) { return a.lo != 0.0 || a.hi != 0.0; }

Range less(const Range &a, const Range &b) { return truth(a.hi < b.lo, a.lo < b.hi); }
Range at_most(const Range &a, const Range &b) { return truth(a.hi <= b.lo, a.lo <= b.hi); }
Range equal(const Range &a, const Range &b) {
    return truth(exact(a) && exact(b) && a.lo == b.lo, a.lo <= b.hi && b.lo <= a.hi);
}
Range negated(const Range &a) { return truth(!possible(a), !certain(a)); }

Range all_of(Args a) {
    bool sure = true, may = true;
    for (int i = 0; i < a.count; ++i) {
        sure = sure && certain(a[i]);
        may = may && possible(a[i]);
    }
    return truth(sure, may);
}
Range any_of(Args a) {
    bool sure = false, may = false;
    for (int i = 0; i < a.count; ++i) {
        sure = sure || certain(a[i]);
        may = may || possible(a[i]);
    }
    return truth(sure, may);
}

Range either(const Range &a, const Range &b) {
    return {std::min(a.lo, b.lo), std::max(a.hi, b.hi)};
}
Range lesser(const Range &a, const Range &b) {
    return {std::min(a.lo, b.lo), std::min(a.hi, b.hi)};
}
Range greater(const Range &a, const Range &b) {
    return {std::max(a.lo, b.lo), std::max(a.hi, b.hi)};
}

template <class F> Range folded(Args a, F f) {
    Range out = a[0];
    for (int i = 1; i < a.count; ++i) {
        out = f(out, a[i]);
    }
    return out;
}

Range if_of(Args a) { return certain(a[0]) ? a[1] : possible(a[0]) ? either(a[1], a[2]) : a[2]; }

// ─── The bounds of an operation's slope ───────────────────────────────────────

Range slope_of_power(Range out, Args a, Args s) {
    const Range by_a = mul(mul(a[1], power(a[0], sub(a[1], kOne))), s[0]);
    return s[1].lo == 0.0 && s[1].hi == 0.0 ? by_a : add(by_a, mul(mul(out, log_of(a[0])), s[1]));
}

Range slope_of_if(Range, Args a, Args s) {
    return certain(a[0]) ? s[1] : possible(a[0]) ? kAny : s[2];
}

Range slope_of_abs(Range, Args a, Args s) {
    const Range down = neg(s[0]);
    return a[0].lo >= 0.0 ? s[0] : a[0].hi <= 0.0 ? down : either(s[0], down);
}

Range slope_of_least(Range, Args a, Args s) {
    Range least = a[0], slope = s[0];
    for (int i = 1; i < a.count; ++i) {
        slope = least.hi < a[i].lo ? slope : a[i].hi < least.lo ? s[i] : either(slope, s[i]);
        least = lesser(least, a[i]);
    }
    return slope;
}

Range slope_of_most(Range, Args a, Args s) {
    Range most = a[0], slope = s[0];
    for (int i = 1; i < a.count; ++i) {
        slope = most.lo > a[i].hi ? slope : a[i].lo > most.hi ? s[i] : either(slope, s[i]);
        most = greater(most, a[i]);
    }
    return slope;
}

Range slope_of_mod(Range, Args a, Args s) {
    return in_one_turn(a[0], a.count > 1 ? a[1] : kOne) ? s[0] : kAny;
}

// Of what goes in steps, and is a constant between them.
Range slope_of_steps(Range out, Args, Args) { return exact(out) ? kZero : kAny; }

// 1/(k·a), the slope of a logarithm.
Range slope_of_log(Args a, Args s, double k) { return mul(reciprocal(mul(a[0], {k, k})), s[0]); }

// 2/√π·exp(-a²), the slope of erf.
Range slope_of_erf(const Range &a) {
    const Range bell = even(a, [](double x) { return -std::exp(-x * x); });
    const double c = 2.0 / std::sqrt(kPi);
    return mul(neg(bell), {c, c});
}

Range sinh_of(const Range &a) {
    return rising(a, [](double x) { return std::sinh(x); });
}
Range cosh_of(const Range &a) {
    return even(a, [](double x) { return std::cosh(x); });
}

} // namespace

// An operation a term can hold. One with no slope can jump, for all that is said here: it is read
// by its bounds alone, in more and shorter stretches.
struct SmoothTerm::Function {
    const char *name;
    Range (*bounds)(Args);
    Range (*slope)(Range out, Args args, Args slopes) = nullptr;
};

const SmoothTerm::Function SmoothTerm::kFunctions[] = {
    {"neg", [](Args a) { return neg(a[0]); }, [](Range, Args, Args s) { return neg(s[0]); }},
    {"+", [](Args a) { return add(a[0], a[1]); },
     [](Range, Args, Args s) { return add(s[0], s[1]); }},
    {"-", [](Args a) { return sub(a[0], a[1]); },
     [](Range, Args, Args s) { return sub(s[0], s[1]); }},
    {"*", [](Args a) { return mul(a[0], a[1]); },
     [](Range, Args a, Args s) { return add(mul(a[0], s[1]), mul(a[1], s[0])); }},
    {"/", [](Args a) { return div(a[0], a[1]); },
     [](Range out, Args a, Args s) { return div(sub(s[0], mul(out, s[1])), a[1]); }},
    {"^", [](Args a) { return power(a[0], a[1]); }, slope_of_power},
    {"root", [](Args a) { return power(a[0], reciprocal(a[1])); }},
    {"%", [](Args a) { return mod(a[0], a[1]); }, slope_of_mod},
    {"mod", [](Args a) { return mod(a[0], a[1]); }, slope_of_mod},
    {"frac", [](Args a) { return mod(a[0], kOne); }, slope_of_mod},

    {"if", if_of, slope_of_if},
    {"<", [](Args a) { return less(a[0], a[1]); }, slope_of_steps},
    {"<=", [](Args a) { return at_most(a[0], a[1]); }, slope_of_steps},
    {">", [](Args a) { return less(a[1], a[0]); }, slope_of_steps},
    {">=", [](Args a) { return at_most(a[1], a[0]); }, slope_of_steps},
    {"==", [](Args a) { return equal(a[0], a[1]); }, slope_of_steps},
    {"!=", [](Args a) { return negated(equal(a[0], a[1])); }, slope_of_steps},
    {"equal", [](Args a) { return equal(a[0], a[1]); }, slope_of_steps},
    {"not_equal", [](Args a) { return negated(equal(a[0], a[1])); }, slope_of_steps},
    {"inrange",
     [](Args a) {
         const Range above = at_most(a[0], a[1]), below = at_most(a[1], a[2]);
         return truth(certain(above) && certain(below), possible(above) && possible(below));
     },
     slope_of_steps},
    {"and", all_of, slope_of_steps},
    {"&", all_of, slope_of_steps},
    {"mand", all_of, slope_of_steps},
    {"or", any_of, slope_of_steps},
    {"|", any_of, slope_of_steps},
    {"mor", any_of, slope_of_steps},
    {"not", [](Args a) { return negated(a[0]); }, slope_of_steps},

    {"abs", [](Args a) { return even(a[0], [](double x) { return x; }); }, slope_of_abs},
    {"min", [](Args a) { return folded(a, lesser); }, slope_of_least},
    {"max", [](Args a) { return folded(a, greater); }, slope_of_most},
    {"clamp", [](Args a) { return lesser(greater(a[1], a[0]), a[2]); }},
    {"floor", [](Args a) { return rising(a[0], [](double x) { return std::floor(x); }); },
     slope_of_steps},
    {"ceil", [](Args a) { return rising(a[0], [](double x) { return std::ceil(x); }); },
     slope_of_steps},
    {"trunc", [](Args a) { return rising(a[0], [](double x) { return std::trunc(x); }); },
     slope_of_steps},
    {"rint", [](Args a) { return rising(a[0], [](double x) { return std::rint(x); }); },
     slope_of_steps},
    {"round", [](Args a) { return rising(a[0], rounded); }, slope_of_steps},
    {"roundn", [](Args a) { return round_to(a[0], a[1]); }, slope_of_steps},
    {"sgn", [](Args a) { return rising(a[0], sign_of); }, slope_of_steps},
    {"sign", [](Args a) { return rising(a[0], sign_of); }, slope_of_steps},

    {"exp", [](Args a) { return rising(a[0], [](double x) { return std::exp(x); }); },
     [](Range out, Args, Args s) { return mul(out, s[0]); }},
    {"expm1", [](Args a) { return rising(a[0], [](double x) { return std::expm1(x); }); },
     [](Range, Args a, Args s) {
         return mul(rising(a[0], [](double x) { return std::exp(x); }), s[0]);
     }},
    {"log", [](Args a) { return log_of(a[0]); },
     [](Range, Args a, Args s) { return slope_of_log(a, s, 1.0); }},
    {"log10",
     [](Args a) {
         return rising_on(a[0], 0.0, kInf, [](double x) { return std::log10(x); });
     },
     [](Range, Args a, Args s) { return slope_of_log(a, s, std::log(10.0)); }},
    {"log2",
     [](Args a) {
         return rising_on(a[0], 0.0, kInf, [](double x) { return std::log2(x); });
     },
     [](Range, Args a, Args s) { return slope_of_log(a, s, std::log(2.0)); }},
    {"log1p",
     [](Args a) {
         return rising_on(a[0], -1.0, kInf, [](double x) { return std::log1p(x); });
     },
     [](Range, Args a, Args s) { return mul(reciprocal(add(kOne, a[0])), s[0]); }},
    {"logn", [](Args a) { return div(log_of(a[0]), log_of(a[1])); }},
    {"sqrt", [](Args a) { return sqrt_of(a[0]); },
     [](Range out, Args, Args s) { return mul(reciprocal(add(out, out)), s[0]); }},
    {"hypot", [](Args a) { return sqrt_of(add(square(a[0]), square(a[1]))); }},

    {"sin", [](Args a) { return sin_of(a[0]); },
     [](Range, Args a, Args s) { return mul(cos_of(a[0]), s[0]); }},
    {"cos", [](Args a) { return cos_of(a[0]); },
     [](Range, Args a, Args s) { return mul(neg(sin_of(a[0])), s[0]); }},
    {"tan", [](Args a) { return div(sin_of(a[0]), cos_of(a[0])); }},
    {"cot", [](Args a) { return div(cos_of(a[0]), sin_of(a[0])); }},
    {"sec", [](Args a) { return reciprocal(cos_of(a[0])); }},
    {"csc", [](Args a) { return reciprocal(sin_of(a[0])); }},
    {"asin",
     [](Args a) {
         return rising_on(a[0], -1.0, 1.0, [](double x) { return std::asin(x); });
     }},
    {"acos",
     [](Args a) {
         return falling(a[0], [](double x) { return std::acos(std::clamp(x, -1.0, 1.0)); });
     }},
    {"atan", [](Args a) { return rising(a[0], [](double x) { return std::atan(x); }); },
     [](Range, Args a, Args s) { return mul(reciprocal(add(kOne, square(a[0]))), s[0]); }},
    {"sinh", [](Args a) { return sinh_of(a[0]); },
     [](Range, Args a, Args s) { return mul(cosh_of(a[0]), s[0]); }},
    {"cosh", [](Args a) { return cosh_of(a[0]); },
     [](Range, Args a, Args s) { return mul(sinh_of(a[0]), s[0]); }},
    {"tanh", [](Args a) { return rising(a[0], [](double x) { return std::tanh(x); }); },
     [](Range, Args a, Args s) { return mul(reciprocal(square(cosh_of(a[0]))), s[0]); }},
    {"asinh", [](Args a) { return rising(a[0], [](double x) { return std::asinh(x); }); }},
    {"acosh",
     [](Args a) {
         return rising_on(a[0], 1.0, kInf, [](double x) { return std::acosh(x); });
     }},
    {"atanh",
     [](Args a) {
         return rising_on(a[0], -1.0, 1.0, [](double x) { return std::atanh(x); });
     }},
    {"erf", [](Args a) { return rising(a[0], [](double x) { return std::erf(x); }); },
     [](Range, Args a, Args s) { return mul(slope_of_erf(a[0]), s[0]); }},
    {"erfc", [](Args a) { return falling(a[0], [](double x) { return std::erfc(x); }); },
     [](Range, Args a, Args s) { return mul(neg(slope_of_erf(a[0])), s[0]); }},
    {"ncdf",
     [](Args a) {
         return rising(a[0], [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); });
     }},
};

std::vector<std::string> SmoothTerm::functions() {
    std::vector<std::string> out;
    for (const Function &f : kFunctions) {
        out.emplace_back(f.name);
    }
    return out;
}

SmoothTerm::SmoothTerm(const std::vector<Op> &ops) {
    static const auto by_name = [] {
        std::unordered_map<std::string, const Function *> out;
        for (const Function &f : kFunctions) {
            out.emplace(f.name, &f);
        }
        return out;
    }();
    std::vector<bool> moves;
    for (const Op &op : ops) {
        const int place = static_cast<int>(values_.size());
        if (op.what == "t" || op.what == "value") {
            moves.push_back(op.what == "t");
            values_.push_back({op.value, op.value});
            if (moves.back()) {
                steps_.push_back({nullptr, 0, 0, place});
            }
            continue;
        }
        const auto found = by_name.find(op.what);
        if (found == by_name.end()) {
            throw std::invalid_argument("a term cannot hold the operation '" + op.what + "'");
        }
        const Step step{found->second, static_cast<int>(reads_.size()),
                        static_cast<int>(op.reads.size()), place};
        bool any = false;
        for (int r : op.reads) {
            if (r < 0 || r >= place) {
                throw std::invalid_argument("an operation reads one that is not before it");
            }
            any = any || moves[r];
            reads_.push_back(r);
        }
        moves.push_back(any);
        if (any) {
            values_.push_back(kAny);
            steps_.push_back(step);
        } else {
            values_.push_back(
                step.function->bounds({values_.data(), reads_.data() + step.first, step.count}));
        }
    }
    if (values_.empty()) {
        throw std::invalid_argument("a term has no operations");
    }
}

std::vector<double> SmoothTerm::constants() const {
    std::vector<double> out;
    for (const Range &v : values_) {
        out.push_back(v.lo);
    }
    for (const Step &step : steps_) {
        out[step.place] = std::numeric_limits<double>::quiet_NaN();
    }
    return out;
}

// ─── A term over a span ───────────────────────────────────────────────────────

namespace {

// How many stretches a span is first cut into, and the least and the most one that is not known is
// cut into after.
constexpr int kFirstCuts = 8, kLeastCuts = 2, kMostCuts = 8;
// A stretch is known where the term is this close to the line between its ends, of all it changes
// by. A change of less than `kNothing` of its size is no change.
constexpr double kKnown = 1e-4, kNothing = 1e-7;
// The shortest stretch, of the times it is among: a jump's, which is a switch.
constexpr double kShortest = 1e-13;
// The most stretches a span is read in.
constexpr std::size_t kMostRead = 3000000;

// A term stands still while it is within this much of a move of where the move starts.
constexpr double kStill = 1e-3;
// A move has a stop where the term stood still for this much of the time from there to half way,
// and for less where it did so from a jump on: the first step from there is chosen by the rates
// there alone. Below these the solver's own steps see the move, by 6,400 random trains of pulses
// of eight kinds, at rtol 1e-9 to 1e-3.
constexpr double kStoodFor = 0.1, kStoodFromAJump = 0.02;
// The least a term moves by, of all it changes by, to have a stop.
constexpr double kLeastMove = 2e-3;

double clipped(double v) { return std::clamp(v, -1e300, 1e300); }

// A term along a span: from each time to the next it goes along the line between its values, or
// jumps.
struct Line {
    std::vector<double> t, v;
    std::vector<char> jumps;
};

// When, from t[i] on and by t[j], `v` is first `by` away from v[i].
double passes(const Line &line, std::size_t i, std::size_t j, double by) {
    const auto off = [&](std::size_t k) { return std::fabs(line.v[k] - line.v[i]); };
    std::size_t k = i + 1;
    while (k < j && off(k) < by) {
        ++k;
    }
    const double before = off(k - 1);
    return line.t[k - 1] + (line.t[k] - line.t[k - 1]) * (by - before) / (off(k) - before);
}

// A time half way up a move, to about a thousandth of the time from where it left: two rate laws
// that read one dose, each times a constant of its own, have one stop at it and not two.
double about(double half_way, double left) {
    if (!(half_way > left)) {
        return half_way;
    }
    const double part = std::exp2(std::floor(std::log2((half_way - left) / 1024.0)));
    return std::round(half_way / part) * part;
}

// The places `v` turns at from `first` to before `end`, with the first and the last: from each to
// the next it goes one way, but for a change of `least` or less.
std::vector<std::size_t> turns_of(const std::vector<double> &v, std::size_t first, std::size_t end,
                                  double least) {
    std::vector<std::size_t> turns{first};
    std::size_t last = first; // the furthest place since the last turn
    int way = 0;
    for (std::size_t k = first + 1; k < end; ++k) {
        const double off = way == 0 ? v[k] - v[first] : (v[k] - v[last]) * way;
        if (way == 0) {
            if (std::fabs(off) > least) {
                way = off > 0.0 ? 1 : -1;
                last = k;
            }
        } else if (off >= 0.0) {
            last = k;
        } else if (-off > least) {
            turns.push_back(last);
            way = -way;
            last = k;
        }
    }
    if (way != 0) {
        turns.push_back(last);
    }
    return turns;
}

// The moves of a term that follow a stretch it stood still over.
std::vector<SmoothTerm::Move> moves_of(const Line &line) {
    std::vector<SmoothTerm::Move> out;
    const auto [low, high] = std::minmax_element(line.v.begin(), line.v.end());
    const double span = *high - *low;
    if (!(span > kNothing * std::max(std::fabs(*low), std::fabs(*high)))) {
        return out;
    }
    for (std::size_t first = 0, end = 0; first < line.t.size(); first = end) {
        // From one jump, where the run restarts, to the next.
        end = first + 1;
        while (end < line.t.size() && !line.jumps[end - 1]) {
            ++end;
        }
        const std::vector<std::size_t> turns = turns_of(line.v, first, end, kLeastMove * span);
        for (std::size_t n = 0; n + 1 < turns.size(); ++n) {
            const std::size_t i = turns[n], j = turns[n + 1];
            const double height = std::fabs(line.v[j] - line.v[i]);
            if (!(height > kLeastMove * span)) {
                continue;
            }
            const double still = kStill * height;
            const double left = passes(line, i, j, still);
            const double half_way = about(passes(line, i, j, 0.5 * height), left);
            // When it was last away from where the move starts: never, since a jump.
            double since = line.t[first], least = kStoodFromAJump;
            for (std::size_t k = i; k > first; --k) {
                const double off = std::fabs(line.v[k - 1] - line.v[i]);
                if (off >= still) {
                    const double after = std::fabs(line.v[k] - line.v[i]);
                    since =
                        line.t[k] - (line.t[k] - line.t[k - 1]) * (still - after) / (off - after);
                    least = kStoodFor;
                    break;
                }
            }
            if (left - since >= least * (half_way - left)) {
                out.push_back({left, half_way});
            }
        }
    }
    return out;
}

} // namespace

// Reads a term over one stretch after another.
class SmoothTerm::Reader {
  public:
    explicit Reader(const SmoothTerm &term)
        : term_(term), values_(term.values_), slopes_(term.values_.size(), kZero) {}

    double at(double t) {
        for (const Step &step : term_.steps_) {
            values_[step.place] =
                step.function ? step.function->bounds(args(step, values_)) : Range{t, t};
        }
        return clipped(values_.back().lo);
    }

    // No further than the term can change by, nor than two slopes that far apart can take it.
    double off(double lo, double hi) {
        for (const Step &step : term_.steps_) {
            Range &value = values_[step.place], &slope = slopes_[step.place];
            if (step.function == nullptr) {
                value = {lo, hi};
                slope = kOne;
                continue;
            }
            value = step.function->bounds(args(step, values_));
            slope = step.function->slope
                        ? step.function->slope(value, args(step, values_), args(step, slopes_))
                        : kAny;
        }
        const Range &value = values_.back(), &slope = slopes_.back();
        return std::fmin(clipped(value.hi) - clipped(value.lo),
                         0.25 * (slope.hi - slope.lo) * (hi - lo));
    }

  private:
    Args args(const Step &step, const std::vector<Range> &of) const {
        return {of.data(), term_.reads_.data() + step.first, step.count};
    }

    const SmoothTerm &term_;
    std::vector<Range> values_, slopes_;
};

double SmoothTerm::at(double t) const { return Reader(*this).at(t); }

double SmoothTerm::off(double lo, double hi) const { return Reader(*this).off(lo, hi); }

SmoothTerm::Reading SmoothTerm::read(double a, double b, bool repeats) const {
    struct Stretch {
        double lo, hi, at, off;
    };
    Reader reader(*this);
    Reading out;
    std::vector<Stretch> todo, next;
    std::vector<std::pair<double, std::pair<double, bool>>> done;
    const auto cut = [&](const Stretch &whole, int cuts, std::vector<Stretch> &into) {
        double lo = whole.lo, at = whole.at;
        for (int k = 1; k <= cuts; ++k) {
            const double hi =
                k == cuts ? whole.hi : whole.lo + (whole.hi - whole.lo) * (double(k) / cuts);
            into.push_back({lo, hi, at, reader.off(lo, hi)});
            lo = hi;
            at = k == cuts ? at : reader.at(hi);
        }
        out.stretches += static_cast<std::size_t>(cuts);
    };
    cut({a, b, reader.at(a), 0.0}, kFirstCuts, todo);
    const double shortest = kShortest * std::max(std::fabs(a), std::fabs(b));
    double low = kInf, high = -kInf;
    while (!todo.empty()) {
        for (const Stretch &s : todo) {
            low = std::min(low, s.at);
            high = std::max(high, s.at);
        }
        const double close =
            std::max(kKnown * (high - low), kNothing * std::max(std::fabs(low), std::fabs(high)));
        const bool full = out.stretches > kMostRead;
        double widest = 0.0;
        next.clear();
        for (const Stretch &s : todo) {
            const bool unknown = s.off > close, jump = unknown && s.hi - s.lo <= shortest;
            if (!unknown || jump || full) {
                done.push_back({s.lo, {s.at, jump}});
                out.unread += unknown && !jump;
            } else {
                next.push_back(s);
                widest = std::max(widest, s.off);
            }
        }
        // The widest first: until a pulse is found, there is nothing to hold the rest against.
        todo.clear();
        for (const Stretch &s : next) {
            if (s.off >= 1e-6 * widest) {
                // How far a smooth term is from the line goes by the square of the length.
                const double cuts = std::ceil(std::sqrt(s.off / close));
                cut(s, static_cast<int>(std::clamp<double>(cuts, kLeastCuts, kMostCuts)), todo);
            } else {
                todo.push_back(s);
            }
        }
    }
    done.push_back({b, {reader.at(b), false}});
    std::sort(done.begin(), done.end(),
              [](const auto &p, const auto &q) { return p.first < q.first; });

    Line line;
    const int spans = repeats ? 3 : 1;
    const std::size_t count = done.size() - (repeats ? 1 : 0);
    for (int k = 0; k < spans; ++k) {
        for (std::size_t i = 0; i < count; ++i) {
            line.t.push_back(done[i].first + k * (b - a));
            line.v.push_back(done[i].second.first);
            line.jumps.push_back(done[i].second.second);
        }
    }
    out.moves = moves_of(line);
    if (repeats) {
        const auto outside = [&](const Move &m) {
            return m.half_way < b || m.half_way >= 2.0 * b - a;
        };
        out.moves.erase(std::remove_if(out.moves.begin(), out.moves.end(), outside),
                        out.moves.end());
    }
    return out;
}

} // namespace bngsim
