// bngsim/include/bngsim/dual.hpp — a dual number, for derivatives that are
// exact where bngsim has no closed form (issue #1330)
//
// A Dual carries a value and its derivative along one direction: v + d·ε with
// ε² = 0. Evaluating a rate law on duals whose seeds are a species' unit vector
// gives that law's value and its partial in the species, to the rounding of the
// value itself and with no step: a difference quotient reads a secant, which
// beside a species at 1e8 stepped a species at 0 by 1.5 (issue #1002), and no
// pair of steps catches every law whose secants agree at both.
//
// The value of every operation is the double the interpreter computes for it,
// operation for operation, so a branch a dual takes is the branch the
// integration took. The derivative is that branch's.
//
// ─── A tie ───────────────────────────────────────────────────────────────────
//
// A state can sit exactly where a law changes branch: `if(X > c, …)` at X = c,
// abs(X) or max(X, 0) at X = 0, floor() at a whole number. There the derivative
// of the branch taken is one of two one-sided derivatives, which differ. Each
// comparison of two duals whose values are equal and whose derivatives are not
// is such a point: dual_context().tied is set, and how it is decided depends on
// dual_context().tie:
//
//   DualTie::Value  as the doubles decide it: the branch the integration took,
//                   and its derivative. abs'(0) is sign(0) = 0, as the closed
//                   form takes it.
//   DualTie::Above  as at the state moved by an infinitesimal step along the
//                   direction (ε > 0): the one-sided derivative from that side,
//                   and the one-sided value of a law that jumps there.
//   DualTie::Below  the same from the other side (ε < 0).
//
// So a caller evaluates with Value, and where that set `tied`, evaluates again
// from Above and from Below: where the answers it builds agree, the derivative
// did not depend on the side, and where they do not, the answer has none.
//
// ─── A leading term ──────────────────────────────────────────────────────────
//
// A value and a derivative do not say how a quantity that is 0 or not finite
// at the state behaves beside it: S^1.5 and S·S at S = 0 are both 0 with a
// derivative of 0, and K/S there is inf, as exp(x) past the largest double is.
// What is formed from such a quantity can have a slope all the same, which the
// rules for a value and a derivative read as ∞/∞ or 0·∞ (issue #2279):
//
//   Vmax/(1 + K/S) at S = 0      is Vmax·S/(K + S), with slope Vmax/K;
//   Vmax·(S^h)^(1/h) at S = 0    is Vmax·S, with slope Vmax.
//
// So a dual whose value is 0 or infinite may hold its leading term along the
// direction: with the state moved by ε along it, the quantity is c·|ε|^order
// to leading order, with one c for ε > 0 (`above`) and one for ε < 0
// (`below`). The order is above 0 for a zero and below 0 for a pole. A species
// at 0 that moves is order 1, K/S order −1, S^1.5 order 1.5, and their
// products, quotients, sums and constant powers follow by the arithmetic of
// leading terms (dual_lead_*): Vmax/(1 + K/S) is (Vmax/K)·ε, order 1. The
// derivative of a zero that holds its leading term is read off it: c at order
// 1, 0 above, not finite below (a vertical tangent, as sqrt(S) at 0 reads).
//
// A side's c is NaN where the quantity has no value on that side (S^1.5 below
// S = 0), and the derivative is then the other side's, as that of S^1.5 has
// always been. Where both sides have one and they differ (sqrt(S·S), which is
// |S|), the state is on a kink: the tie is met, Above and Below take their
// side's, and Value keeps the derivative the rules above give without the
// leading term (0 for sqrt(S·S), as abs'(0) is).
//
// A leading term is held only where it is known. A dual with none is what it
// always was: a zero whose derivative is 0 may not move at all (sqrt(S) read
// along another species), or may move at an order nothing here followed
// (cos(S) − 1), and an infinite value may be an overflow (1 + x^n past the
// largest double), whose reciprocal and its derivative are 0. Every operation
// on duals none of which holds or begins a leading term gives the value and
// derivative it gave before there were any, but one: a zero that is `constant`
// (below) times a finite value, or over a value that is not 0, is 0 all along
// the direction, and its derivative 0 where the product rule reads 0·∞.
//
// One more thing is kept for the sums of leading terms: whether a dual is
// `constant` along the direction, as a number, an input the direction does not
// move and any arithmetic on those are. S^h + T^h with T held at 0 leads as
// S^h does, where beside a zero that may move at an order of its own
// (cos(S) − 1) a term of an order above 1 may not lead.
//
// ─── Two speeds ──────────────────────────────────────────────────────────────
//
// A leading term is three doubles and a flag beside every value, and nearly
// every evaluation holds none: carried by every dual, it made each evaluation
// cost more, on laws with no zero and no pole as on the others (issue #2279).
// So there are two types, from one template (BasicDual). A Dual is a value and
// a derivative and nothing else, what it was before there were leading terms,
// and a LeadDual holds the leading term as well.
//
// A leading term begins only where a zero that moves (a value of 0 whose
// derivative is a number other than 0, dual_zero_moves) is
//
//   the divisor of a value that is finite and not 0   (K/S, a pole),
//   the base of a power with a constant exponent      (S^h),
//   the argument of sqrt                              (sqrt(S)), or
//   one of two such zeros multiplied together         (S·S);
//
// every other operation holds one only where an operand of it does. A Dual
// computes at such a point what it always did and notes it in the thread's
// context (dual_note_lead_begins). It notes one more point: a product or a
// quotient whose value is 0 and whose derivative is no number, where a
// LeadDual reads the derivative of a zero that is `constant` times or over a
// finite value as 0 (operator*, operator/). An evaluation on Duals that noted
// none is then, by the section above, the evaluation on LeadDuals, value for
// value and derivative for derivative. One that noted one is done again on
// LeadDuals by its caller, and that one's answers are kept (model_dual.cpp).
// A zero that does not move is not noted: sqrt(T) at T = 0 read along another
// species begins nothing.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace bngsim {

enum class DualTie : int { Value = 0, Above = 1, Below = -1 };

// One branch a law took (dual_note_branch): what decided it, a comparison's
// order, a step's value, abs's sign or a table's piece.
struct DualBranch {
    double taken = 0.0;
};

// The calls of hypot(u, v) that the model's functions make, in the order they make
// them, which is one order for every direction at one state. hypot has a corner where
// u and v are both 0: along a direction that moves either, it is |ε|·√(u'² + v'²), with
// one slope for ε > 0 and the other sign's for ε < 0 (issue #2538).
struct DualHypots {
    struct Call {
        double u = 0.0, du = 0.0;
        double v = 0.0, dv = 0.0;
        int function = -1; // whose text makes the call
    };
    std::vector<Call> calls;
    // Which calls, by their place above, take the slope of one side: 1 for ε > 0,
    // -1 for ε < 0, 0 for as the values decide it. One past its end is 0.
    std::vector<int> side;
    int function = -1; // the one evaluated now, -1 outside of them

    // Keeps a call, and gives back its side.
    int note(const Call &call) {
        const std::size_t k = calls.size();
        calls.push_back(call);
        return k < side.size() ? side[k] : 0;
    }
};

struct DualContext {
    DualTie tie = DualTie::Value;
    bool tied = false; // a tie was met since this was last cleared
    // Where set, the calls of hypot are kept in it, and take the sides it gives.
    DualHypots *hypots = nullptr;
    // Where set, each branch taken is appended, in the order the laws take
    // them: two states whose records differ are on different branches of some
    // law (NetworkModel::dual_branches).
    std::vector<DualBranch> *branches = nullptr;
    // How many points a leading term begins at (dual_note_lead_begins) the
    // thread's evaluations on Duals have met: an evaluation reads it before
    // and after (model_dual.cpp).
    std::uint64_t lead_notes = 0;
};

// One per thread: a NetworkModel is evaluated on one thread at a time (every
// fan-out clones it), and the context belongs to the evaluation in progress.
inline DualContext &dual_context() {
    thread_local DualContext context;
    return context;
}

inline void dual_note_branch(double taken) {
    DualContext &ctx = dual_context();
    if (ctx.branches != nullptr) {
        ctx.branches->push_back(DualBranch{taken});
    }
}

// Whether two records (dual_note_branch) are of different branches: of
// different lengths (an if() read the other way), or with an entry that
// differs. NaN is the same as NaN.
inline bool dual_branches_differ(const std::vector<DualBranch> &from,
                                 const std::vector<DualBranch> &to) {
    if (from.size() != to.size()) {
        return true;
    }
    for (std::size_t k = 0; k < from.size(); ++k) {
        const double a = from[k].taken, b = to[k].taken;
        if (!(a == b || (std::isnan(a) && std::isnan(b)))) {
            return true;
        }
    }
    return false;
}

// A product's derivative a'·b + a·b'. A term whose derivative is 0 is left out
// rather than multiplied, so that a value that is not finite times a factor
// that does not move is not NaN: (k·X)' at k = inf, X' = 0 has no derivative to
// give, but k' = 0 and X = 0 is 0·inf in the sum, which the value already is.
inline double dual_product_derivative(double av, double ad, double bv, double bd) {
    double out = 0.0;
    if (ad != 0.0) {
        out += ad * bv;
    }
    if (bd != 0.0) {
        out += av * bd;
    }
    return out;
}

// What a LeadDual holds beside its value and derivative, and a Dual does not:
// an empty base, so that a Dual is two doubles (see "Two speeds" above).
template <bool Lead> struct DualLeadTerm {};
template <> struct DualLeadTerm<true> {
    // The leading term of a value that is 0 or infinite (see "A leading term"
    // above): c·|ε|^order, c = `above` for ε > 0 and `below` for ε < 0, NaN on
    // a side the quantity has no value on. An order of 0: none is held.
    double order = 0.0;
    double above = 0.0;
    double below = 0.0;
    // Whether the quantity is the same all along the direction. False where it
    // is not known to be: a derivative of 0 does not say so (S·S at S = 0).
    bool constant = true;
};

template <bool Lead> struct BasicDual;
using Dual = BasicDual<false>;    // a value and a derivative
using LeadDual = BasicDual<true>; // and the leading term of a zero or a pole

// How a compares with b, ties included: see the definition below.
template <bool Lead> inline int dual_order(const BasicDual<Lead> &a, const BasicDual<Lead> &b);
// The result `r` of a + sign·b, a·b or a/b by the rules for a value and a
// derivative, with the leading term the operands' give it: see the definitions
// below.
inline LeadDual dual_lead_sum(const LeadDual &a, const LeadDual &b, double sign, LeadDual r);
inline LeadDual dual_lead_product(const LeadDual &a, const LeadDual &b, LeadDual r);
inline LeadDual dual_lead_quotient(const LeadDual &a, const LeadDual &b, LeadDual r);
// A zero with a derivative: one that moves along the direction, at order 1,
// where the derivative is a number. Where it is divided by, raised to a power,
// rooted or multiplied by another, a leading term begins. This much is all a
// Dual's operation tests on its way, the derivative first: most of what a
// direction's evaluation computes does not move along it, and is past the
// test at that.
template <bool Lead> inline bool dual_zero_moves(const BasicDual<Lead> &x) {
    return x.d != 0.0 && x.v == 0.0;
}
// A zero that is the same all along the direction (a LeadDual's `constant`;
// a template so that it is read where LeadDual is complete).
template <bool Lead> inline bool dual_constant_zero(const BasicDual<Lead> &x) {
    return x.constant && x.order == 0.0 && x.v == 0.0;
}
// A Dual's note of such a point, in the thread's context, so that a note made
// in one thread does not have an evaluation in another done again. Reaching a
// thread-local is a call on some platforms (macOS), so the note is made out of
// line, on the cold path of the operations that may make one, and costs an
// evaluation that notes nothing no more than that branch.
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline, cold))
#endif
    inline void dual_note_lead_begins() {
    ++dual_context().lead_notes;
}

template <bool Lead> struct BasicDual : DualLeadTerm<Lead> {
    double v = 0.0; // the value
    double d = 0.0; // its derivative along the seeded direction

    constexpr BasicDual() = default;
    // Implicit, so that a literal or a constant reads as a dual with no
    // derivative, as the evaluator's templates write them (T(0), T(1)).
    constexpr BasicDual(double value) : v(value) {}
    constexpr BasicDual(double value, double derivative) : v(value), d(derivative) {
        if constexpr (Lead) {
            this->constant = false;
        }
    }
    // A quantity that is linear in the state and the parameters the direction
    // is taken in (a species, a parameter, an observable): constant along the
    // direction where its derivative is 0.
    static constexpr BasicDual input(double value, double derivative) {
        BasicDual x(value, derivative);
        if constexpr (Lead) {
            x.constant = derivative == 0.0;
        }
        return x;
    }

    explicit constexpr operator double() const { return v; }
    explicit constexpr operator float() const { return static_cast<float>(v); }
    explicit constexpr operator int() const { return static_cast<int>(v); }
    explicit constexpr operator long() const { return static_cast<long>(v); }
    explicit constexpr operator long long() const { return static_cast<long long>(v); }
    explicit constexpr operator unsigned long() const { return static_cast<unsigned long>(v); }
    explicit constexpr operator unsigned long long() const {
        return static_cast<unsigned long long>(v);
    }
    explicit constexpr operator bool() const { return v != 0.0; }

    BasicDual &operator+=(const BasicDual &o) { return *this = *this + o; }
    BasicDual &operator-=(const BasicDual &o) { return *this = *this - o; }
    BasicDual &operator*=(const BasicDual &o) { return *this = *this * o; }
    BasicDual &operator/=(const BasicDual &o) { return *this = *this / o; }
    // A value stepped by 1 is no longer the zero or the pole a leading term
    // was held for.
    BasicDual &operator++() {
        v += 1.0;
        if constexpr (Lead) {
            this->order = this->above = this->below = 0.0;
        }
        return *this;
    }
    BasicDual &operator--() {
        v -= 1.0;
        if constexpr (Lead) {
            this->order = this->above = this->below = 0.0;
        }
        return *this;
    }
    BasicDual operator++(int) {
        BasicDual was = *this;
        ++*this;
        return was;
    }
    BasicDual operator--(int) {
        BasicDual was = *this;
        --*this;
        return was;
    }

    // Hidden friends, found by argument-dependent lookup only: a declaration
    // at namespace scope would hide the built-in and library overloads every
    // other unqualified call in namespace bngsim reaches.
    friend BasicDual operator+(const BasicDual &a) { return a; }
    friend BasicDual operator-(const BasicDual &a) {
        BasicDual r(-a.v, -a.d);
        if constexpr (Lead) {
            r.order = a.order;
            r.above = -a.above;
            r.below = -a.below;
            r.constant = a.constant;
        }
        return r;
    }
    friend BasicDual operator+(const BasicDual &a, const BasicDual &b) {
        BasicDual r(a.v + b.v, a.d + b.d);
        if constexpr (Lead) {
            r.constant = a.constant && b.constant;
            if (a.order != 0.0 || b.order != 0.0) {
                return dual_lead_sum(a, b, 1.0, r);
            }
        }
        return r;
    }
    friend BasicDual operator-(const BasicDual &a, const BasicDual &b) {
        BasicDual r(a.v - b.v, a.d - b.d);
        if constexpr (Lead) {
            r.constant = a.constant && b.constant;
            if (a.order != 0.0 || b.order != 0.0) {
                return dual_lead_sum(a, b, -1.0, r);
            }
        }
        return r;
    }
    // A product of two zeros begins a leading term (S·S, order 2), so that a
    // root of it has one (sqrt(S·S)).
    friend BasicDual operator*(const BasicDual &a, const BasicDual &b) {
        BasicDual r(a.v * b.v, dual_product_derivative(a.v, a.d, b.v, b.d));
        if constexpr (Lead) {
            // A zero that is constant times a finite factor is 0 all along the
            // direction: T·S at T = 0, beside which a term of S still leads in
            // a sum (sqrt(S·S + T·S) is |S| there, issue #2279). So its
            // derivative is 0, where the product rule reads 0·∞ = NaN: T times
            // a vertical tangent, T·Vmax/(1 + (K/S)^a) at S = T = 0, whose
            // slope along S is 0 since the slope of Vmax/(1 + (K/S)^a) is
            // read off its leading term.
            const bool held = r.v == 0.0 && (dual_constant_zero(a) || dual_constant_zero(b));
            r.constant = (a.constant && b.constant) || held;
            if (held && std::isnan(r.d)) {
                r.d = 0.0;
            }
            if (a.order != 0.0 || b.order != 0.0 || (a.v == 0.0 && b.v == 0.0)) {
                return dual_lead_product(a, b, r);
            }
        } else if (r.v == 0.0 && ((dual_zero_moves(a) && dual_zero_moves(b)) || std::isnan(r.d))) {
            // Whether the derivatives are numbers is not asked, as it is of
            // the others: a product is too short for the test, and a note
            // that nothing begins at costs an evaluation and no more. A zero
            // whose derivative is no number is noted too, for the rule above,
            // which only a LeadDual knows enough to apply.
            dual_note_lead_begins();
        }
        return r;
    }
    // (a/b)' = (a' − (a/b)·b')/b. Over a divisor that has overflowed, the
    // quotient of a finite value is 0 and so is its derivative: 1/(1 + u) for
    // a u = x^n or exp(x) past the largest double has the derivative
    // −u'/(1 + u)², which is −n/(x·u) or −1/u and goes to 0, where the formula
    // reads ∞/∞.
    // A divisor that is infinite at a pole is another matter (issue #2279):
    // 1 + K/S at S = 0 has b'/b² → −1/K, and Vmax over it the slope Vmax/K.
    // A division by a zero that moves begins the pole's leading term, which
    // the divisor then holds, and the quotient's derivative is read off its
    // own (dual_lead_quotient). A divisor that holds none is the overflow.
    // A zero over a zero that moves is no pole (0/0), and begins none.
    friend BasicDual operator/(const BasicDual &a, const BasicDual &b) {
        const double q = a.v / b.v;
        BasicDual r;
        if (b.d == 0.0) {
            r = BasicDual(q, a.d == 0.0 ? 0.0 : a.d / b.v);
        } else if (std::isinf(b.v) && std::isfinite(a.v) && std::isfinite(a.d)) {
            r = BasicDual(q, 0.0);
        } else {
            const double num = (a.d == 0.0 ? 0.0 : a.d) - q * b.d;
            r = BasicDual(q, num / b.v);
            // A Dual's note, on the one branch a divisor that moves comes to,
            // and of a zero whose derivative is no number there (the first
            // rule below).
            if constexpr (!Lead) {
                if ((b.v == 0.0 && std::isfinite(b.d) && a.v != 0.0 && std::isfinite(a.v)) ||
                    (q == 0.0 && std::isnan(r.d))) {
                    dual_note_lead_begins();
                }
            }
        }
        if constexpr (Lead) {
            // So is a zero that is constant over a divisor that is not 0, and
            // its derivative is 0 where the rule reads 0·∞ = NaN: T/(1 +
            // Vmax/(1 + (K/S)^a)) at S = T = 0. A zero that holds a leading
            // term over a value that is infinite, holds none and is constant
            // is 0 all along too (a constant pole, T^(−1) at T = 0), where
            // a'/b reads ∞/∞: S^a/T^(−1) at S = T = 0. Over one that may move,
            // a zero of order below 1 has a slope that turns on how fast the
            // divisor grows, 0 over exp(1/S) and infinite over ln(S) or
            // ln(S·S), whose derivative reads 0, and it is left no number.
            const bool held = r.v == 0.0 && dual_constant_zero(a);
            r.constant = (a.constant && b.constant) || held;
            if (std::isnan(r.d) && (held || (r.v == 0.0 && a.order > 0.0 && std::isinf(b.v) &&
                                             b.order == 0.0 && b.constant))) {
                r.d = 0.0;
            }
            if (a.order != 0.0 || b.order != 0.0 || (b.v == 0.0 && b.d != 0.0)) {
                return dual_lead_quotient(a, b, r);
            }
        }
        return r;
    }
    friend bool operator<(const BasicDual &a, const BasicDual &b) { return dual_order(a, b) == -1; }
    friend bool operator>(const BasicDual &a, const BasicDual &b) { return dual_order(a, b) == 1; }
    friend bool operator<=(const BasicDual &a, const BasicDual &b) {
        const int o = dual_order(a, b);
        return o == -1 || o == 0;
    }
    friend bool operator>=(const BasicDual &a, const BasicDual &b) {
        const int o = dual_order(a, b);
        return o == 1 || o == 0;
    }
    friend bool operator==(const BasicDual &a, const BasicDual &b) { return dual_order(a, b) == 0; }
    friend bool operator!=(const BasicDual &a, const BasicDual &b) { return dual_order(a, b) != 0; }
};

// A Dual is the two doubles it was before there were leading terms, so that
// an evaluation that holds none costs what it did (issue #2279).
static_assert(sizeof(Dual) == 2 * sizeof(double), "a Dual is a value and a derivative only");

// ─── The arithmetic of leading terms ─────────────────────────────────────────

// A leading term c·|ε|^order, or none (`held` false).
struct DualLead {
    double order = 0.0;
    double above = 0.0;
    double below = 0.0;
    bool held = false;
};

// Two orders that are one but for the rounding of the exponents they were
// multiplied and added up from: h·(1/h) is 1 − 2⁻⁵³ at h = 49.
inline bool dual_same_order(double p, double q) {
    return std::abs(p - q) <=
           16.0 * std::numeric_limits<double>::epsilon() * std::max(std::abs(p), std::abs(q));
}

// The leading term of x along the direction: the one it holds; of a value
// that is finite and not 0, the value (order 0); of a zero whose derivative is
// a number other than 0, the derivative times ε (order 1: d above, −d below,
// each side's c being that of |ε|). None otherwise: a zero that does not move
// or moves at an order not followed, an infinite value that is no pole, a NaN.
inline DualLead dual_lead(const LeadDual &x) {
    DualLead g;
    if (x.order != 0.0) {
        g.order = x.order;
        g.above = x.above;
        g.below = x.below;
        g.held = true;
    } else if (x.v == 0.0) {
        if (x.d != 0.0 && std::isfinite(x.d)) {
            g.order = 1.0;
            g.above = x.d;
            g.below = -x.d;
            g.held = true;
        }
    } else if (std::isfinite(x.v)) {
        g.above = g.below = x.v;
        g.held = true;
    }
    return g;
}

// `r`, a value and derivative by the rules that hold no leading term, given
// the leading term `g` where r is the zero or the pole g is of. A zero's
// derivative is then g's: c at order 1, 0 above it, ±∞ below. Along ε < 0 the
// quantity is `below`·(−ε)^order, so the derivative from that side is the
// negative of that. A side with no value (NaN) leaves the other's; two sides
// that differ are a kink, where the tie is met and Value keeps r's own.
// A c that is 0 or not finite is no leading term (the terms cancelled, or the
// coefficient left the doubles), and g is not held.
inline LeadDual dual_with_lead(LeadDual r, DualLead g) {
    if (!g.held) {
        return r;
    }
    const bool zero = r.v == 0.0 && g.order > 0.0;
    const bool pole = std::isinf(r.v) && g.order < 0.0;
    if (!zero && !pole) {
        return r;
    }
    const bool no_above = std::isnan(g.above);
    const bool no_below = std::isnan(g.below);
    const auto is_c = [](double c) { return std::isfinite(c) && c != 0.0; };
    if ((no_above && no_below) || !(no_above || is_c(g.above)) || !(no_below || is_c(g.below))) {
        return r;
    }
    if (dual_same_order(g.order, 1.0)) {
        g.order = 1.0;
    }
    r.order = g.order;
    r.above = g.above;
    r.below = g.below;
    if (pole) {
        return r;
    }
    const auto slope = [&](double c) {
        if (g.order == 1.0) {
            return c;
        }
        return g.order > 1.0 ? 0.0 : std::copysign(std::numeric_limits<double>::infinity(), c);
    };
    const double from_above = no_above ? 0.0 : slope(g.above);
    const double from_below = no_below ? 0.0 : -slope(g.below);
    if (no_below) {
        r.d = from_above;
    } else if (no_above) {
        r.d = from_below;
    } else if (from_above == from_below) {
        r.d = from_above;
    } else {
        DualContext &ctx = dual_context();
        ctx.tied = true;
        if (ctx.tie == DualTie::Above) {
            r.d = from_above;
        } else if (ctx.tie == DualTie::Below) {
            r.d = from_below;
        }
    }
    return r;
}

// a·b: the orders add and each side's c multiply.
inline LeadDual dual_lead_product(const LeadDual &a, const LeadDual &b, LeadDual r) {
    const DualLead x = dual_lead(a), y = dual_lead(b);
    if (!x.held || !y.held) {
        return r;
    }
    DualLead g;
    g.order = x.order + y.order;
    g.above = x.above * y.above;
    g.below = x.below * y.below;
    g.held = true;
    return dual_with_lead(r, g);
}

// a/b: the orders subtract and each side's c divide. Vmax over a pole of
// order −1 is a zero of order 1, whose derivative is Vmax over the pole's c.
inline LeadDual dual_lead_quotient(const LeadDual &a, const LeadDual &b, LeadDual r) {
    const DualLead x = dual_lead(a), y = dual_lead(b);
    if (!x.held || !y.held) {
        return r;
    }
    DualLead g;
    g.order = x.order - y.order;
    g.above = x.above / y.above;
    g.below = x.below / y.below;
    g.held = true;
    return dual_with_lead(r, g);
}

// a + sign·b: the term of the lower order, and of two of one order their sum
// (which is none where it is 0: the terms cancelled, and what is left is of
// an order not followed). A zero with no leading term and a derivative of 0 is
// of an order above 1 or does not move, so that a term of order 1 or below
// beside it leads; so does a term of any order beside a zero that is constant.
// Beside a zero that may move, a term of an order above 1 may lead or not, and
// the sum holds none.
inline LeadDual dual_lead_sum(const LeadDual &a, const LeadDual &b, double sign, LeadDual r) {
    DualLead x = dual_lead(a), y = dual_lead(b);
    y.above *= sign;
    y.below *= sign;
    const auto flat_zero = [](const LeadDual &u) {
        return u.order == 0.0 && u.v == 0.0 && u.d == 0.0;
    };
    if (x.held && y.held) {
        if (dual_same_order(x.order, y.order)) {
            x.above += y.above;
            x.below += y.below;
            return dual_with_lead(r, x);
        }
        // Where the term of the higher order has no value on a side, neither
        // has the sum.
        DualLead &low = x.order < y.order ? x : y;
        const DualLead &high = x.order < y.order ? y : x;
        if (std::isnan(high.above)) {
            low.above = high.above;
        }
        if (std::isnan(high.below)) {
            low.below = high.below;
        }
        return dual_with_lead(r, low);
    }
    if (x.held && flat_zero(b) && (x.order <= 1.0 || b.constant)) {
        return dual_with_lead(r, x);
    }
    if (y.held && flat_zero(a) && (y.order <= 1.0 || a.constant)) {
        return dual_with_lead(r, y);
    }
    return r;
}

// ─── Comparison, and the tie ─────────────────────────────────────────────────

// -1, 0 or +1 as a is below, level with or above b at the state moved along the
// direction by an infinitesimal step on the side `tie` says; Value decides a
// tie as level. A NaN on either side compares as nothing does (unordered = 2).
template <bool Lead> inline int dual_order(const BasicDual<Lead> &a, const BasicDual<Lead> &b) {
    dual_note_branch(a.v < b.v ? -1.0 : (a.v > b.v ? 1.0 : (a.v == b.v ? 0.0 : 2.0)));
    if (a.v < b.v) {
        return -1;
    }
    if (a.v > b.v) {
        return 1;
    }
    if (!(a.v == b.v)) {
        return 2; // unordered: a NaN
    }
    if (a.d == b.d) {
        return 0;
    }
    DualContext &ctx = dual_context();
    ctx.tied = true;
    switch (ctx.tie) {
    case DualTie::Above:
        return a.d < b.d ? -1 : 1;
    case DualTie::Below:
        return a.d < b.d ? 1 : -1;
    case DualTie::Value:
    default:
        return 0;
    }
}

// ─── Functions of a dual ─────────────────────────────────────────────────────
//
// In namespace dualmath, not bngsim, so that they hide nothing: a declaration
// of `floor` or `abs` in namespace bngsim would be what every unqualified call
// there finds first, through a conversion from double, instead of <cmath>'s.

namespace dualmath {

// ─── Steps: a law constant between jumps ─────────────────────────────────────

// The value of a step function f (floor, ceil, …) of `x` with derivative 0, at
// the state, or, on a side `tie` names, just off it: f(x) where f is constant
// near x, and where x sits on a jump with x' ≠ 0, the tie is met and Above
// (Below) reads f just past the jump in the direction x moves (against it).
// `jumps(x)` says whether x is a jump of f; `f_after(x, up)` is f just above
// (up) or just below x.
template <bool Lead, class F, class Jumps, class After>
inline BasicDual<Lead> dual_step(const BasicDual<Lead> &x, F &&f, Jumps &&jumps, After &&after) {
    const double value = f(x.v);
    dual_note_branch(value);
    if (x.d == 0.0 || !std::isfinite(x.v) || !jumps(x.v)) {
        return BasicDual<Lead>(value);
    }
    DualContext &ctx = dual_context();
    ctx.tied = true;
    switch (ctx.tie) {
    case DualTie::Above:
        return BasicDual<Lead>(after(x.v, x.d > 0.0));
    case DualTie::Below:
        return BasicDual<Lead>(after(x.v, x.d < 0.0));
    case DualTie::Value:
    default:
        return BasicDual<Lead>(value);
    }
}

inline bool dual_is_whole(double x) { return std::floor(x) == x; }

template <bool Lead> inline BasicDual<Lead> floor(const BasicDual<Lead> &x) {
    return dual_step(
        x, [](double u) { return std::floor(u); }, dual_is_whole,
        [](double u, bool up) { return up ? u : u - 1.0; });
}
template <bool Lead> inline BasicDual<Lead> ceil(const BasicDual<Lead> &x) {
    return dual_step(
        x, [](double u) { return std::ceil(u); }, dual_is_whole,
        [](double u, bool up) { return up ? u + 1.0 : u; });
}
template <bool Lead> inline BasicDual<Lead> trunc(const BasicDual<Lead> &x) {
    return dual_step(
        x, [](double u) { return std::trunc(u); },
        [](double u) { return dual_is_whole(u) && u != 0.0; },
        [](double u, bool up) {
            // Toward zero: just above a positive whole number it is the number,
            // just below it the one before; the reverse below zero.
            if (u > 0.0) {
                return up ? u : u - 1.0;
            }
            return up ? u + 1.0 : u;
        });
}

// ─── Smooth functions ────────────────────────────────────────────────────────

// f(x) with derivative f'(x)·x'. The chain factor is not formed where x' = 0,
// so a derivative that is not finite at a point no direction moves is not NaN
// (sqrt(0) read as a constant).
template <bool Lead> inline BasicDual<Lead> dual_chain(double value, double fprime, double xd) {
    return BasicDual<Lead>(value, xd == 0.0 ? 0.0 : fprime * xd);
}

template <bool Lead> inline BasicDual<Lead> exp(const BasicDual<Lead> &x) {
    const double e = std::exp(x.v);
    return dual_chain<Lead>(e, e, x.d);
}
template <bool Lead> inline BasicDual<Lead> expm1(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::expm1(x.v), std::exp(x.v), x.d);
}
template <bool Lead> inline BasicDual<Lead> log(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::log(x.v), 1.0 / x.v, x.d);
}
template <bool Lead> inline BasicDual<Lead> log10(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::log10(x.v), 1.0 / (x.v * 2.302585092994045684), x.d);
}
template <bool Lead> inline BasicDual<Lead> log1p(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::log1p(x.v), 1.0 / (1.0 + x.v), x.d);
}
// sqrt(x) is x^(1/2) to its leading term too: half the order, and the root of
// each side's c (NaN on a side where x is below 0). The chain factor above
// reads the root of a zero of order 2 as 0·∞, taken for 0: sqrt(S·S) at S = 0,
// which is |S| (issue #2279).
template <bool Lead> inline BasicDual<Lead> sqrt(const BasicDual<Lead> &x) {
    const double r = std::sqrt(x.v);
    BasicDual<Lead> out = dual_chain<Lead>(r, 0.5 / r, x.d);
    if constexpr (Lead) {
        out.constant = x.constant;
        if (x.order != 0.0 || (x.v == 0.0 && x.d != 0.0)) {
            DualLead g = dual_lead(x);
            g.order *= 0.5;
            g.above = std::sqrt(g.above);
            g.below = std::sqrt(g.below);
            return dual_with_lead(out, g);
        }
    } else if (dual_zero_moves(x)) {
        if (std::isfinite(x.d)) {
            dual_note_lead_begins();
        }
    }
    return out;
}
template <bool Lead> inline BasicDual<Lead> sin(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::sin(x.v), std::cos(x.v), x.d);
}
template <bool Lead> inline BasicDual<Lead> cos(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::cos(x.v), -std::sin(x.v), x.d);
}
template <bool Lead> inline BasicDual<Lead> tan(const BasicDual<Lead> &x) {
    const double t = std::tan(x.v);
    return dual_chain<Lead>(t, 1.0 + t * t, x.d);
}
template <bool Lead> inline BasicDual<Lead> asin(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::asin(x.v), 1.0 / std::sqrt(1.0 - x.v * x.v), x.d);
}
template <bool Lead> inline BasicDual<Lead> acos(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::acos(x.v), -1.0 / std::sqrt(1.0 - x.v * x.v), x.d);
}
template <bool Lead> inline BasicDual<Lead> atan(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::atan(x.v), 1.0 / (1.0 + x.v * x.v), x.d);
}
template <bool Lead> inline BasicDual<Lead> sinh(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::sinh(x.v), std::cosh(x.v), x.d);
}
template <bool Lead> inline BasicDual<Lead> cosh(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::cosh(x.v), std::sinh(x.v), x.d);
}
template <bool Lead> inline BasicDual<Lead> tanh(const BasicDual<Lead> &x) {
    const double t = std::tanh(x.v);
    return dual_chain<Lead>(t, 1.0 - t * t, x.d);
}
template <bool Lead> inline BasicDual<Lead> asinh(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::asinh(x.v), 1.0 / std::sqrt(x.v * x.v + 1.0), x.d);
}
template <bool Lead> inline BasicDual<Lead> acosh(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::acosh(x.v), 1.0 / std::sqrt(x.v * x.v - 1.0), x.d);
}
template <bool Lead> inline BasicDual<Lead> atanh(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::atanh(x.v), 1.0 / (1.0 - x.v * x.v), x.d);
}
template <bool Lead> inline BasicDual<Lead> erf(const BasicDual<Lead> &x) {
    // d/dx erf(x) = 2/√π·e^(−x²)
    return dual_chain<Lead>(std::erf(x.v), 1.12837916709551257390 * std::exp(-x.v * x.v), x.d);
}
template <bool Lead> inline BasicDual<Lead> erfc(const BasicDual<Lead> &x) {
    return dual_chain<Lead>(std::erfc(x.v), -1.12837916709551257390 * std::exp(-x.v * x.v), x.d);
}
// ψ(x), the digamma function, for Γ'(x) = Γ(x)·ψ(x): the recurrence
// ψ(x) = ψ(x + 1) − 1/x up to x ≥ 10, then the asymptotic series, which is
// right to rounding there (its next term is 691/(32760·x¹²)); reflection
// below 0.
inline double dual_digamma(double x) {
    constexpr double pi = 3.14159265358979323846;
    if (x <= 0.0 && std::floor(x) == x) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x < 0.0) {
        return dual_digamma(1.0 - x) - pi / std::tan(pi * x);
    }
    double shift = 0.0;
    while (x < 10.0) {
        shift -= 1.0 / x;
        x += 1.0;
    }
    const double r = 1.0 / x;
    const double r2 = r * r;
    return shift + std::log(x) - 0.5 * r -
           r2 * (1.0 / 12 - r2 * (1.0 / 120 - r2 * (1.0 / 252 - r2 * (1.0 / 240 - r2 / 132))));
}
template <bool Lead> inline BasicDual<Lead> tgamma(const BasicDual<Lead> &x) {
    const double g = std::tgamma(x.v);
    return BasicDual<Lead>(g, x.d == 0.0 ? 0.0 : g * dual_digamma(x.v) * x.d);
}

// |x|, as (x < 0) ? −x : x: the value is the interpreter's to the sign of a
// zero, and at x = 0 with x' ≠ 0 the tie is met. Value takes sign(0) = 0 for the
// derivative there, as the closed form does (issue #507); Above and Below take
// the one-sided derivative, |x'| and −|x'|.
// Of a zero or a pole that holds its leading term, |x| holds |c| on each side.
template <bool Lead> inline BasicDual<Lead> dual_abs(const BasicDual<Lead> &x) {
    const double value = (x.v < 0.0) ? -x.v : x.v;
    dual_note_branch(x.v > 0.0 ? 1.0 : (x.v < 0.0 ? -1.0 : x.v));
    if constexpr (Lead) {
        if (x.order != 0.0) {
            DualLead g = dual_lead(x);
            g.above = std::abs(g.above);
            g.below = std::abs(g.below);
            return dual_with_lead(
                BasicDual<Lead>(value, x.v > 0.0 ? x.d : (x.v < 0.0 ? -x.d : 0.0)), g);
        }
    }
    if (x.v > 0.0) {
        return BasicDual<Lead>(value, x.d);
    }
    if (x.v < 0.0) {
        return BasicDual<Lead>(value, -x.d);
    }
    if (x.d == 0.0 || !(x.v == 0.0)) {
        return BasicDual<Lead>(value, x.v == 0.0 ? 0.0 : x.d); // NaN stays NaN
    }
    DualContext &ctx = dual_context();
    ctx.tied = true;
    switch (ctx.tie) {
    case DualTie::Above:
        return BasicDual<Lead>(value, std::abs(x.d));
    case DualTie::Below:
        return BasicDual<Lead>(value, -std::abs(x.d));
    case DualTie::Value:
    default:
        return BasicDual<Lead>(value, 0.0);
    }
}
template <bool Lead> inline BasicDual<Lead> abs(const BasicDual<Lead> &x) {
    BasicDual<Lead> r = dual_abs(x);
    if constexpr (Lead) {
        r.constant = x.constant;
    }
    return r;
}

// sign(x): 1, 0 or −1, constant but at 0, where it jumps.
template <bool Lead> inline BasicDual<Lead> sgn(const BasicDual<Lead> &x) {
    return dual_step(
        x, [](double u) { return u > 0.0 ? 1.0 : (u < 0.0 ? -1.0 : 0.0); },
        [](double u) { return u == 0.0; }, [](double, bool up) { return up ? 1.0 : -1.0; });
}

// a^b. The derivative is b·a^(b−1)·a' + a^b·ln(a)·b', each term formed only
// where its seed is not 0: a power with a constant exponent, at a base of 0,
// has the derivative of b·a^(b−1)·a' alone (0 at b > 1, a' at b = 1, not finite
// below), and ln(0) does not enter it. That is the closed form's account of a
// zero base too (issue #541). std::pow(a, b) is the value, as the interpreter's.
// Two terms are left out where the power does not move along them: at an
// exponent of 0 the power is 1 whatever the base (pow(x, 0) = 1, at x = 0 too),
// and at a power of 0 (a base of 0 and an exponent above 0) it stays 0 as the
// exponent moves, where a^b·ln(a)·b' reads 0·(−∞): a Hill coefficient over a
// species at 0.
// A base held at 0 under an exponent that moves through 0 is a jump: 0^0 = 1
// between 0^b = 0 above and inf below. It has no derivative along the
// exponent, so it is given NaN, where a^b·ln(a)·b' reads −inf, which is what a
// power that is continuous and steep there reads (x^x at 0, as √x reads +inf).
// A caller can then take an infinite derivative of a finite value for a
// vertical tangent, whose value is its limit, and no other power's is one
// (issue #2242, the species-factor rule in model_dual.cpp).
// A power with a constant exponent of a base that is a zero or a pole has the
// base's leading term to that power: the order times the exponent, and each
// side's c to the exponent (NaN where the base is below 0 on that side and the
// exponent is not whole, as the power is). S^h at S = 0 begins one, of order
// h, and its derivative is the one above. A power of it has one in turn, where
// b·a^(b−1)·a' reads ∞·0 and was taken for 0: (S^h)^(1/h) is S (issue #2279).
template <bool Lead>
inline BasicDual<Lead> pow(const BasicDual<Lead> &a, const BasicDual<Lead> &b) {
    const double value = std::pow(a.v, b.v);
    double d = 0.0;
    if (a.d != 0.0 && b.v != 0.0) {
        // b·a^(b−1), with a^(b−1) from pow so that a = 0 at b = 1 gives 1.
        d += b.v * std::pow(a.v, b.v - 1.0) * a.d;
        // A Dual's note, on the branch a base that moves comes to: a zero
        // under a constant exponent (see below).
        if constexpr (!Lead) {
            if (a.v == 0.0 && std::isfinite(a.d) && b.d == 0.0 && std::isfinite(b.v)) {
                dual_note_lead_begins();
            }
        }
    }
    if (b.d != 0.0 && value != 0.0) {
        if (a.v == 0.0 && a.d == 0.0 && b.v == 0.0) {
            return BasicDual<Lead>(value, std::numeric_limits<double>::quiet_NaN());
        }
        d += value * std::log(a.v) * b.d;
    }
    BasicDual<Lead> out(value, d);
    if constexpr (Lead) {
        if (b.d == 0.0 && b.v != 0.0 && std::isfinite(b.v) &&
            (a.order != 0.0 || (a.v == 0.0 && a.d != 0.0))) {
            DualLead g = dual_lead(a);
            g.order *= b.v;
            g.above = std::pow(g.above, b.v);
            g.below = std::pow(g.below, b.v);
            return dual_with_lead(out, g);
        }
        out.constant = a.constant && b.constant;
    }
    return out;
}

// fmod(a, b) = a − trunc(a/b)·b: slope 1 in a and −trunc(a/b) in b, jumping
// where a/b is a nonzero whole number. Off a jump the value is std::fmod's, as
// the interpreter's; just past one, on a side, the side's.
template <bool Lead>
inline BasicDual<Lead> fmod(const BasicDual<Lead> &a, const BasicDual<Lead> &b) {
    const BasicDual<Lead> q = trunc(a / b);
    if (q.v == std::trunc(a.v / b.v)) {
        return BasicDual<Lead>(std::fmod(a.v, b.v), a.d - q.v * b.d);
    }
    return BasicDual<Lead>(a.v - q.v * b.v, a.d - q.v * b.d);
}

template <bool Lead>
inline BasicDual<Lead> atan2(const BasicDual<Lead> &y, const BasicDual<Lead> &x) {
    const double r2 = x.v * x.v + y.v * y.v;
    double d = 0.0;
    if (y.d != 0.0) {
        d += x.v / r2 * y.d;
    }
    if (x.d != 0.0) {
        d -= y.v / r2 * x.d;
    }
    return BasicDual<Lead>(std::atan2(y.v, x.v), d);
}

template <bool Lead>
inline BasicDual<Lead> hypot(const BasicDual<Lead> &a, const BasicDual<Lead> &b) {
    const BasicDual<Lead> r = sqrt((a * a) + (b * b));
    DualHypots *kept = dual_context().hypots;
    if (kept == nullptr || kept->function < 0) {
        return r;
    }
    const int side = kept->note({a.v, a.d, b.v, b.d, kept->function});
    return side == 0 ? r : BasicDual<Lead>(r.v, side * std::hypot(a.d, b.d));
}

} // namespace dualmath
} // namespace bngsim

namespace std {
// The evaluator asks numeric_limits of its number type (a NaN, an infinity, an
// epsilon); a dual's are those of its value, with no derivative.
template <bool Lead> class numeric_limits<bngsim::BasicDual<Lead>> : public numeric_limits<double> {
  public:
    static constexpr bngsim::BasicDual<Lead> min() noexcept {
        return numeric_limits<double>::min();
    }
    static constexpr bngsim::BasicDual<Lead> max() noexcept {
        return numeric_limits<double>::max();
    }
    static constexpr bngsim::BasicDual<Lead> lowest() noexcept {
        return numeric_limits<double>::lowest();
    }
    static constexpr bngsim::BasicDual<Lead> epsilon() noexcept {
        return numeric_limits<double>::epsilon();
    }
    static constexpr bngsim::BasicDual<Lead> round_error() noexcept {
        return numeric_limits<double>::round_error();
    }
    static constexpr bngsim::BasicDual<Lead> infinity() noexcept {
        return numeric_limits<double>::infinity();
    }
    static constexpr bngsim::BasicDual<Lead> quiet_NaN() noexcept {
        return numeric_limits<double>::quiet_NaN();
    }
    static constexpr bngsim::BasicDual<Lead> signaling_NaN() noexcept {
        return numeric_limits<double>::signaling_NaN();
    }
    static constexpr bngsim::BasicDual<Lead> denorm_min() noexcept {
        return numeric_limits<double>::denorm_min();
    }
};
} // namespace std
