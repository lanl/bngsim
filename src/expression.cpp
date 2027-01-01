// bngsim/src/expression.cpp — ExprTk-based expression evaluator
//
// ExprTk replaces muParser and provides BNG-compatible aliases.
// Supports underscore-prefixed constants, built-in functions, and time().
//
// Note: BNG2.pl's muParser exposes simulation time as the zero-arg function
// time() and leaves t free as an ordinary identifier. We mirror that here so
// that BNGL models defining a parameter / observable / species named `t`
// (a common counter pattern, e.g. `Molecules t counter()`) load successfully.

// ExprTk is a large header — compile once here.
// Disable some ExprTk features we don't need to speed up compilation.
#define exprtk_disable_string_capabilities
#define exprtk_disable_rtl_io_file
#define exprtk_disable_rtl_vecops
// BNG is case-sensitive for parameter names (e.g., k3 ≠ K3).
// ExprTk defaults to case-insensitive, which silently merges k3/K3
// into the same variable and produces incorrect trajectories.
#define exprtk_disable_caseinsensitivity
// ExprTk on dual numbers too (issue #1330): what has to be declared before
// exprtk.hpp, then exprtk.hpp, by the header that has it compute arithmetic in
// the order the text gives it, then the overloads its templates find for a
// Dual. The order is the point, so each is its own block: clang-format sorts
// the includes within a block, and sorted, the first comes last.
#include "exprtk_dual_pre.hpp"

#include "bngsim/exprtk_as_written.hpp"

#include "exprtk_dual.hpp"

#include "bngsim/c_locale_numbers.hpp"
#include "bngsim/expr_compat.hpp"
#include "bngsim/expression.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef _WIN32
#include <pthread.h>
#endif

// The parsers on dual numbers read a law as the parser on doubles does.
BNGSIM_EXPRTK_AS_WRITTEN(bngsim::Dual)
BNGSIM_EXPRTK_AS_WRITTEN(bngsim::LeadDual)

namespace bngsim {

// ─── Mratio: confluent hypergeometric ratio M(a+1,b+1,z)/M(a,b,z) ───────────
//
// Direct port of BNG2.pl Perl2/Expression.pm `sub Mratio`
// (Fortran by W. S. Hlavacek 2018; Perl by L. A. Harris 2019).
//
// Uses Gauss's continued fraction for the ratio of contiguous Kummer 1F1
// functions, evaluated by the modified Lentz method
// [Lentz 1976 Applied Optics 15:668-671; Thompson & Barnett 1986 J Comput
// Phys 64:490-509].
//
// CF coefficients (q_j = 1 for all j; q_0 = 0):
//   p_1 = 1
//   p_2 = z * [a - (b+0)] / [(b+0) * (b+1)]
//   p_3 = z * (a + 1)     / [(b+1) * (b+2)]
//   p_4 = z * [a - (b+1)] / [(b+2) * (b+3)]
//   p_5 = z * (a + 2)     / [(b+3) * (b+4)]
//   ...
//
// Why Lentz rather than the direct power-series for M: Lentz works with
// the per-step ratio Δ_j = C_j·D_j ≈ 1 and never accumulates the partial
// sums of M(a,b,z) and M(a+1,b+1,z) themselves. For BNG inputs with large
// negative-integer `a` and large `|z|` (e.g. test_Mratio_1: a=-1000, b=9001,
// z=-10000) the equivalent series partial sums peak around 1.5e308 — past
// double's representable range — and the ratio becomes inf/inf = nan. Lentz
// stays O(1) throughout and converges in a few hundred iterations even on
// those inputs.
//
// This is the single source of truth for mratio across BNGsim: the host
// MratioFunction adapter below and the vendored NFsim mu::Parser ExprTk shim
// both call it (the shim via <bngsim/expr_compat.hpp>). See issue #49.
// ─── Where the continued fraction below can be trusted (issue #453) ─────────
//
// Outside a certain region the fraction converges to something that is not the
// ratio. It does not fail or hang: `|Delta - 1|` decays smoothly and
// geometrically into a false limit, exactly as it does into the true one, and
// then the answer is returned. Errors reach a factor of a thousand and in
// places the sign is wrong.
//
// Three things follow from that, all of them measured rather than assumed:
//
//   * No stopping test can fix it. Requiring more consecutive hits, watching
//     the error history for a plateau, demanding a minimum iteration count —
//     none of them separate a false stop from a real one, because on the way in
//     the two look the same.
//   * Iterating longer cannot fix it either. At 120 digits the same recurrence
//     does reach the true value, but only after about 1600 steps where double
//     precision settles at about 84. By then rounding has frozen the iterates.
//   * So the only honest answer is to decide beforehand whether the arguments
//     are ones the fraction handles, and to refuse when they are not.
//
// The region, from 1599 argument triples checked against a 40 to 60 digit
// reference:
//
//   * `a` a negative integer: safe by construction, not by measurement. The
//     odd partial numerator carries z*(a+k) and reaches exactly zero at k = -a,
//     so the fraction TERMINATES. What it computes there is a finite exact sum.
//     Not `a == 0`: the odd numerators start at k = 1, so for a = 0 none of them
//     vanishes and the fraction runs on (issue #768). mratio(0, 1, 100) is
//     (e^100 - 1)/100 = 2.69e41 and this returned 1.28e15; mratio(0, 0.5, 40)
//     came back negative.
//   * `a <= 0` with `z <= 0`: 487 triples, none wrong. This is also where BNG
//     models live, since a model builds a = -min(AT,BT) and z = -1/Keq. It
//     stays true when a fit moves the counts off the integers, which is why the
//     rule is written this way rather than as a bound on |z*a|/b^2 alone: such
//     a bound refuses test_Mratio_1's own fit path.
//     Except past z = -20 with b - a < 1, which the grid never reached (issue
//     #1080). There the fraction converges to the ratio but loses about
//     10*eps*sqrt(-z)/(b - a) of it, so with both b and |a| tiny it is wrong:
//     with b in [1e-12, 10], |a| in [1e-15, 10] and z in [-2000, 0], 2605 of
//     20000 triples were off by more than 1e-8, the worst by 1.2e-2, and past
//     z = -1e5 by factors. mratio(-1e-12, 1e-9, -25) returned 5.56205069e-11
//     where the ratio is 5.56205472e-11. That corner is summed directly up to
//     z = -700 (mratio_series below) and refused here, which leaves anything
//     further out to the asymptotic route. With b - a >= 1 the loss is below
//     1e-13 out to z = -1e6, and what BNG builds, a = -min(AT,BT) with
//     b = |AT-BT| + 1, has b - a >= 1 in any case. The corner is written as
//     0 < b - a < 1 with b < 1. For a <= 0 that is the same thing, since there
//     b - a < 1 already puts b below 1, and it also takes a positive a below
//     b (issue #1793; see the last clause).
//   * |z| <= 20: the fraction was right at every one of 3400 hostile triples
//     with |z| up to 50, chosen with small b and a on both sides of zero. The
//     first wrong answer anywhere appears at |z| = 60 and is marginal (2e-08);
//     the first serious one at |z| = 75. Twenty leaves a factor of three.
//     No false limit there, but not every digit either (issue #1080): with
//     |a| tiny next to a b below 1 the fraction lost up to 4.4e-7 near z = 20,
//     and with b itself tiny just over 1e-8 near z = -20, here and in the
//     clause above. Those arguments never reach this rule now; see
//     mratio_series below.
//   * b^2 >= 64*|z*a|, and for a positive z also 2*z <= b: the odd partial
//     numerators are z*(a+k)/((b+k-2)(b+k-1)), so the first half of this is the
//     statement that they start small and the fraction is a contraction from
//     the first step. The factor 64 is where leaks reached zero on the grid,
//     with a margin: 32 was the last value that leaked nothing and 16 still let
//     two through. The second half bounds the even partial numerators, which
//     the first half does not reach at all; see the note on issue #456 below.
//     A positive a below a b under 1 reached the fraction past z = -20 through
//     this clause alone (issue #1793). A tiny enough a passes it,
//     0 < a <= b^2/(64|z|), and there the fraction lost what it loses in the
//     corner above, about 10*eps*sqrt(-z)/b: mratio(1e-30, 2e-12, -3e4)
//     returned 7.047e-17 where the ratio is 6.667e-17. With b in [1e-15, 1),
//     a log-uniform below b and z in [-1e7, -20], 11857 of 20000 triples were
//     off by more than 1e-8, the worst by a factor of 7000 and with the wrong
//     sign. So the corner takes them. It stops at b = 1 because above that,
//     with b - a < 1, this clause admits only a tiny a beside a b within about
//     1/(64|z|) of 1, or a b past about 64|z|, and the fraction is clean at
//     both: worst 2.3e-14 over 5000 triples of the first kind and 4.4e-16 over
//     5000 of the second. Past z = -700 nothing else answers the second kind,
//     so a corner of every a < b would refuse what is right today,
//     mratio(99999.5, 1e5, -1000) among them.
//
// All of it for `b > 0` only (issue #768). The grids behind every clause had a
// positive b, and with b negative and not an integer the fraction settles on a
// false limit inside each of them: 21 of 200 triples wrong at a < 0 and z <= 0
// (mratio(-22.52, -25.18, -12.00) came back positive where the ratio is
// -2.337), 28 of 200 at |z| <= 20, and 16 of 200 even where a is a negative
// integer and the fraction terminates, out to the wrong sign
// (mratio(-20, -23.34, -10.87) returned 5.935 where the ratio is -2.073). BNG
// builds b = |AT-BT| + 1, so no model it writes has b <= 0.
//
// Nor where b and |alpha*z| are both subnormal, below 2.2e-308, with alpha = a
// for a positive z and b - a for a negative one, as in mratio_series (issue
// #1793). The series takes every such argument with |alpha| < 1 and a z it sums
// at, so what reaches this clause is mostly |alpha| >= 1, and there the
// fraction was more than 1e-8 off at 112 of 615 triples,
// mratio(4.39, 9.4e-323, 1.73e-322) among them (0.1098 for 0.1101), with
// nothing to tell which. z = 0 and alpha = 0 are left alone: the ratio is 1 at
// the first and the fraction returns it to rounding, and the second has no
// small term at all.
//
// Everything else is refused, unless the asymptotic route below can vouch for
// an answer of its own. That still gives up cases the fraction would have got
// right, since it is right most of the time in the uncertain region, but there
// is no way to tell which ones, and a loud refusal is worth more than a number
// that is usually right.
//
// The `2*z <= b` companion on the last clause is issue #456. Without it the
// clause admitted a corner the grid behind issue #453 never sampled: positive
// z with a large b, where the fraction was wrong 60 times out of 3191 answers.
// `mratio(1, 901, 3000)` returned -0.4287 where the ratio is 630.7. The reason
// the clause missed it is that b*b >= 64*|z*a| bounds only the odd partial
// numerators, which carry z*(a+k); the even ones carry z*(a-b-k), so for a
// large b they are about z/b however small z*a is. Where that turns is sharp
// and it is at z = b: over 597 triples the fraction is clean through z/b =
// 1.02 and 12 of 47 are wrong at 1.05. Negative z does not need the companion
// and does not get it, measured clean out to |z|/b = 300, because there the
// partial numerators alternate in sign and the fraction stays a contraction.
// Half of b leaves a factor of two under a threshold whose position is
// understood rather than merely observed.
static bool mratio_cf_is_trustworthy(double a, double b, double z) {
    if (!(b > 0.0)) {
        return false;
    }
    if (a < 0.0 && a == std::floor(a)) {
        return true;
    }
    if (a < b && b < 1.0 && z < -20.0 && b - a < 1.0) {
        return false;
    }
    if (z != 0.0 && b < 2.2250738585072014e-308) {
        const double alpha = z > 0.0 ? a : b - a;
        const double x = z > 0.0 ? z : -z;
        if (alpha != 0.0 && alpha * x > -2.2250738585072014e-308 &&
            alpha * x < 2.2250738585072014e-308) {
            return false;
        }
    }
    if (a <= 0.0 && z <= 0.0) {
        return true;
    }
    if (std::abs(z) <= 20.0) {
        return true;
    }
    if (b * b < 64.0 * std::abs(z * a)) {
        return false;
    }
    return z <= 0.0 || 2.0 * z <= b;
}

// ─── The asymptotic route, for arguments the fraction is refused (issue #456) ─
//
// Refusing everything outside the region above costs answers that are perfectly
// obtainable, just not by that fraction. For a large |z| the ratio has an
// asymptotic expansion in which the Gamma factors cancel between numerator and
// denominator, and that cancellation is the whole point: the individual Kummer
// functions overflow a double long before their ratio does.
//
//   z -> -inf:  R(a,b,z) = (b/(-z)) * 2F0(a+1, a-b+1; ; -1/z)
//                                   / 2F0(a,   a-b+1; ; -1/z)
//   z -> +inf:  R(a,b,z) = (b/a)    * 2F0(b-a, -a;    ;  1/z)
//                                   / 2F0(b-a, 1-a;   ;  1/z)
//
// Both series are divergent, so each is summed to its smallest term, which is
// where a Poincare expansion comes closest to the function it represents. That
// term is then an estimate of how close, and it is what makes this route safe
// to add at all: it certifies its own accuracy, so it is used only where the
// estimate is small and the refusal is kept everywhere else. The estimate was
// measured against a 40 to 60 digit reference and is honest to within about a
// factor of ten, so the 1e-10 below is worth roughly 1e-9 in the worst case.
//
// Over 5955 argument triples this turns 1179 refusals into answers, every one
// of them correct, and the worst error among them is 2.7e-11. Refusals fall
// from 46.4% of the grid to 28.5%.
//
// The fraction keeps priority wherever it is trusted. This route only ever
// looks at arguments that were going to be refused, so it cannot change an
// answer that is being given today, only replace a refusal with a value.

// isfinite() is a <math.h> macro, and the MIR JIT strips the system headers
// before handing the generated C to c2mir, so the copy of this routine in the
// generated source has no isfinite to call. Both copies spell the test out the
// same way instead, which is what keeps them numerically identical. NaN fails
// it because every comparison against a NaN is false, and so does an infinity.
// A magnitude past 1e308 is refused rather than classified, which is safe --
// refusing is always allowed -- and no argument a model produces is near it.
static bool mratio_is_finite(double v) { return v <= 1.0e308 && v >= -1.0e308; }

// Sum 2F0(alpha, beta; ; x) to its smallest term. Returns the sum; *last_term
// receives the magnitude of the final term added, the accuracy estimate.
//
// A term of exactly zero ends the series early, which happens whenever alpha or
// beta passes through a non-positive integer. The estimate is still the last
// term that was added rather than the zero that stopped it. Reporting zero
// there would be a claim the series never made: one that stops after a single
// term has demonstrated no decay at all, and calling that exact collapses the
// answer to b/(-z): at a=300, b=301, z=-21 it returned 14.33 where the ratio is
// 0.9998. Carrying the last real term forward refuses those and keeps the cases
// where the series did decay before it terminated.
static double mratio_2f0(double alpha, double beta, double x, double *last_term) {
    // A backstop rather than a tuning knob: raising it to 4000 or lowering it to
    // 200 changes nothing about which arguments get an answer, because the ones
    // that reach it are refused on the dropped branch instead. The median series
    // here is one term long and the 90th percentile is 200.
    constexpr int max_terms = 500;
    double t = 1.0;
    double s = 1.0;
    for (int k = 0; k < max_terms; ++k) {
        const double next = t * (alpha + k) * (beta + k) * x / (k + 1.0);
        if (next == 0.0 || std::abs(next) >= std::abs(t)) {
            break;
        }
        s += next;
        t = next;
    }
    *last_term = std::abs(t);
    return s;
}

// The size of the branch the expansion drops, relative to the one it keeps, as
// a logarithm. For a large |z| the Kummer function is a sum of an algebraic
// branch carrying 1/Gamma(b-a) and an exponential one carrying exp(z)/Gamma(a);
// each formula above keeps whichever dominates and drops the other, so the
// dropped branch is the error the smallest term does not account for.
//
// Working in logs is what keeps this finite: the two branches differ by
// hundreds of orders of magnitude in the cases that matter.
//
// This is also what handles the two arguments where the expansion has no
// algebraic term to keep. When b-a is a non-positive integer, 1/Gamma(b-a) is
// zero, so for z < 0 the branch being kept is absent and what is left is the
// branch being dropped. lgamma is +inf at exactly those points, which sends the
// ratio to +inf and refuses, with no separate test needed. The mirror case for
// z > 0 is a non-positive integer a, and lgamma handles that one the same way.
// Without this, M(a,a,z) over itself came back as 5e-06 where it is exactly 1.
static double mratio_dropped_branch_log(double a, double b, double z) {
    const double log_z = std::log(std::abs(z));
    double den;
    double num;
    if (z < 0.0) {
        den = std::lgamma(b - a) - std::lgamma(a) + z + (2.0 * a - b) * log_z;
        num = std::lgamma(b - a) - std::lgamma(a + 1.0) + z + (2.0 * a - b + 1.0) * log_z;
    } else {
        den = std::lgamma(a) - std::lgamma(b - a) - z + (b - 2.0 * a) * log_z;
        num = std::lgamma(a + 1.0) - std::lgamma(b - a) - z + (b - 2.0 * a - 1.0) * log_z;
    }
    // Written so that a NaN refuses. A NaN loses every comparison, so taking the
    // larger of the two would quietly drop it and hand back the other one, and
    // `!(x <= 0.0)` is true for a NaN as well as for anything positive. A
    // positive value is a refusal in any case, since it says the branch being
    // dropped is the larger of the two -- that is the +inf a Gamma pole gives.
    // A -inf is the opposite and is welcome: the dropped branch is nothing.
    if (!(den <= 0.0) || !(num <= 0.0)) {
        return 1.0;
    }
    return den > num ? den : num;
}

// Returns true and writes the ratio to *out when the expansion can vouch for
// it, false when it cannot. Every comparison is written so that a NaN fails it
// and refuses, rather than passing by accident.
static bool mratio_asymptotic(double a, double b, double z, double *out) {
    constexpr double tol = 1.0e-10;
    if (z == 0.0 || !mratio_is_finite(a) || !mratio_is_finite(b) || !mratio_is_finite(z)) {
        return false;
    }

    double sum_num = 0.0;
    double sum_den = 0.0;
    double err_num = 0.0;
    double err_den = 0.0;
    double coeff = 0.0;
    if (z < 0.0) {
        const double x = -1.0 / z;
        sum_num = mratio_2f0(a + 1.0, a - b + 1.0, x, &err_num);
        // a == 0 is M(0, b, z) = 1, which is all its expansion says: every term
        // after the first carries a, and with 1/Gamma(a) = 0 it drops no branch.
        // The zero-term rule above would report the unit first term as the
        // error and refuse; it guards a sum that stopped without showing it had
        // decayed, and this one is exact. It matters for a = 0 past z = -700
        // with 0 < b < 1 (issue #1080), the one a = 0, z < 0, b > 0 the rule
        // refuses, which the fraction got right unless b was tiny. A b <= 0
        // asks here too and is answered on the same terms as any other.
        // An a so small that the second term, a*(a-b+1)/(-z), underflows to
        // zero is the same sum to the last bit, since every later term carries
        // a as well (issue #1793), and the zero-term rule would refuse it for
        // the same reason: mratio(-5e-324, 0.5, -701) was refused, where a = 0
        // gives 7.137766037665143e-4 and the ratio is 7.137766037665144e-4.
        // An a - b + 1 of exactly zero is a series that does end there, and is
        // left to the rule.
        if (a == 0.0 || (a - b + 1.0 != 0.0 && a * (a - b + 1.0) * x == 0.0)) {
            sum_den = 1.0;
            err_den = 0.0;
        } else {
            sum_den = mratio_2f0(a, a - b + 1.0, x, &err_den);
        }
        coeff = b / (-z);
    } else {
        // a == 0 would divide by zero below. With z > 0 it is summed exactly
        // before the fraction is asked (issue #768); refused here in any case.
        if (a == 0.0) {
            return false;
        }
        const double x = 1.0 / z;
        sum_num = mratio_2f0(b - a, -a, x, &err_num);
        sum_den = mratio_2f0(b - a, 1.0 - a, x, &err_den);
        coeff = b / a;
    }
    if (sum_num == 0.0 || sum_den == 0.0 || !mratio_is_finite(sum_num) ||
        !mratio_is_finite(sum_den)) {
        return false;
    }

    // Anything above zero means the dropped branch is at least as large as the
    // kept one, which is past useless and also keeps the exp() below in range.
    const double dropped = mratio_dropped_branch_log(a, b, z);
    if (!(dropped <= 0.0)) {
        return false;
    }
    const double relative =
        err_num / std::abs(sum_num) + err_den / std::abs(sum_den) + std::exp(dropped);
    if (!(relative <= tol)) {
        return false;
    }

    const double value = coeff * sum_num / sum_den;
    if (!mratio_is_finite(value)) {
        return false;
    }
    *out = value;
    return true;
}

double expr_compat::rint(double x) { return std::floor(x + 0.5); }

double expr_compat::mratio_dz(double a, double b, double z) {
    const double r = expr_compat::mratio(a, b, z);
    // The shifted call is refused for a above -1, and the generated copy reads
    // its NaN there as the cue for the second expression below. This one throws
    // instead, which used to escape from here and fail the derivative at the
    // very arguments that expression exists for: mratio_dz(1e-30, 2e-12, -25)
    // raised, where the compiled helper returns 1.389e-11, right to 1e-15. A
    // throw is read as that NaN, so the two copies take the same branch. One
    // from the call above, which refuses the value itself, still goes out.
    double shifted = std::numeric_limits<double>::quiet_NaN();
    try {
        shifted = expr_compat::mratio(a + 1.0, b + 1.0, z);
    } catch (const std::runtime_error &) {
    }
    if (mratio_is_finite(shifted)) {
        return r * ((a + 1.0) / (b + 1.0) * shifted - (a / b) * r);
    }
    return (b - (b - z) * r) / z - (a / b) * r * r;
}

// ─── Numeric literals, read as strtod reads them ─────────────────────────────
//
// ExprTk's string_to_real accumulates the digits in a double and then scales by
// a power of ten, rounding at each step, where strtod — and so a C compiler,
// and so codegen — rounds once. About a quarter of six-digit literals with a
// negative exponent came out one ulp off, so the interpreter and the compiled
// path disagreed silently, and at a threshold that is a whole step:
// round(0.49999999999999997) was 1 interpreted and 0 compiled. The header is
// vendored unmodified (test_exprtk_vendoring.py pins it), so the literal is
// respelled before ExprTk sees it instead.

namespace {

bool exprtk_reads(const std::string &text, double &value) {
    return exprtk::details::string_to_real(text, value);
}

// A spelling of the finite, non-negative double `v` that ExprTk reads as `v`.
std::string exact_spelling(double v) {
    // Its shortest decimal digits as an integer D and an exponent E. ExprTk
    // reads an integer below 2^53 exactly and scales it by one exactly
    // representable power of ten (up to 1e22) in one multiply or divide, which
    // rounds once, to the double nearest D*10^E — strtod's answer, and v,
    // since those digits round-trip. Checked rather than assumed, because a
    // 16- or 17-digit D or a larger exponent falls outside that.
    for (int digits = 1; digits <= 17; ++digits) {
        char buf[40];
        c_snprintf(buf, sizeof(buf), "%.*e", digits - 1, v);
        if (c_strtod(buf, nullptr) != v) {
            continue;
        }
        const char *e = std::strchr(buf, 'e');
        std::string mantissa;
        for (const char *c = buf; c != e; ++c) {
            if (*c != '.') {
                mantissa += *c;
            }
        }
        int exponent = std::atoi(e + 1) - (digits - 1);
        while (mantissa.size() > 1 && mantissa.back() == '0') {
            mantissa.pop_back();
            ++exponent;
        }
        const std::string candidate =
            exponent == 0 ? mantissa : mantissa + "e" + std::to_string(exponent);
        double read = 0.0;
        if (exprtk_reads(candidate, read) && read == v) {
            return candidate;
        }
        break;
    }
    // Exactly: v is M*2^e with M an odd integer below 2^53. Every factor is an
    // integer ExprTk reads exactly, and a multiply or divide by a power of two
    // is exact (each partial result lies between M and v), so the constant
    // ExprTk folds is v itself.
    int exp2 = 0;
    const double frac = std::frexp(v, &exp2);
    auto mant = static_cast<long long>(std::ldexp(frac, 53));
    int scale = exp2 - 53;
    while (mant != 0 && mant % 2 == 0) {
        mant /= 2;
        ++scale;
    }
    std::string out = "(" + std::to_string(mant);
    for (int left = std::abs(scale); left > 0;) {
        const int step = std::min(left, 52);
        out += (scale < 0 ? '/' : '*') + std::to_string(1LL << step);
        left -= step;
    }
    return out + ")";
}

// End of the number token ExprTk's lexer would scan from `i` (scan_number),
// or npos where it would report a malformed number.
std::size_t number_token_end(const std::string &expr, std::size_t i) {
    bool dot = false, exp = false, exp_sign = false, exp_digit = false;
    const auto digit = [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; };
    while (i < expr.size()) {
        const char c = expr[i];
        if (c == '.') {
            if (dot) {
                return std::string::npos;
            }
            dot = true;
        } else if (c == 'e' || c == 'E') {
            if (i + 1 >= expr.size() ||
                (expr[i + 1] != '+' && expr[i + 1] != '-' && !digit(expr[i + 1]))) {
                return std::string::npos;
            }
            exp = true;
        } else if (exp && (c == '+' || c == '-') && !exp_digit) {
            if (exp_sign) {
                return std::string::npos;
            }
            exp_sign = true;
        } else if (exp && digit(c)) {
            exp_digit = true;
        } else if (!digit(c)) {
            break;
        }
        ++i;
    }
    return i;
}

// End of the symbol token ExprTk's lexer would scan from `i`, a letter or an
// underscore (scan_symbol): word characters, and a '.' that another word
// character follows.
std::size_t symbol_token_end(const std::string &expr, std::size_t i) {
    const auto word = [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
    };
    std::size_t j = i + 1;
    while (j < expr.size() &&
           (word(expr[j]) || (expr[j] == '.' && j + 1 < expr.size() && word(expr[j + 1])))) {
        ++j;
    }
    return j;
}

} // namespace

std::string expr_compat::exact_literals(const std::string &expr) {
    const auto letter = [](char c) { return std::isalpha(static_cast<unsigned char>(c)) != 0; };
    const auto digit = [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; };
    std::string out;
    out.reserve(expr.size());
    // What the last token copied was, spaces between tokens aside: a number
    // (`true` and `false` among them, which ExprTk reads as numbers), or a
    // name ExprTk multiplies against a number after it, which is any but its
    // reserved words.
    enum class Last { other, number, name };
    Last last = Last::other;
    std::size_t i = 0;
    while (i < expr.size()) {
        const char c = expr[i];
        if (letter(c) || c == '_') {
            // A symbol, copied whole so its digits are never read as a number.
            const std::size_t j = symbol_token_end(expr, i);
            const std::string name = expr.substr(i, j - i);
            out += name;
            last = name == "true" || name == "false"         ? Last::number
                   : exprtk::details::is_reserved_word(name) ? Last::other
                                                             : Last::name;
            i = j;
            continue;
        }
        if (digit(c) || (c == '.' && i + 1 < expr.size() && digit(expr[i + 1]))) {
            const std::size_t j = number_token_end(expr, i);
            if (j == std::string::npos) {
                out.append(expr, i, std::string::npos); // ExprTk reports it
                break;
            }
            const std::string token = expr.substr(i, j - i);
            char *end = nullptr;
            const double v = c_strtod(token.c_str(), &end);
            double read = 0.0;
            // Below the normal range ExprTk reads nothing at all (it refuses
            // the exponent), where strtod and the C compiler give the subnormal.
            // ExprTk's lexer multiplies a number against a bracket after it,
            // but refuses two numbers in a row: `2 0.45723577511449437`,
            // respelled `2 (8236827465704387/4503599627370496/4)`, would read as
            // the product, where the text as written is refused. Such a literal
            // is left as written, for ExprTk to refuse.
            if (end == token.c_str() + token.size() && std::isfinite(v) &&
                !(exprtk_reads(token, read) && read == v) && last != Last::number) {
                const std::string spelled = exact_spelling(v);
                // ExprTk's lexer multiplies a closing bracket against the number
                // after it, but not against a bracket: after a call that opens a
                // second statement (issue #1415). `abs(B)0.49999999999999997`
                // came back the literal alone, so the product is written out.
                // So it is after a name: a bracket after a function's name
                // would call it, where `exp 0.49999999999999997` is refused as
                // `exp*0.49999999999999997`, as `exp 0.5` is.
                const std::size_t at = out.find_last_not_of(" \t\n\v\f\r");
                if (spelled[0] == '(' && at != std::string::npos &&
                    (out[at] == ')' || out[at] == ']' || out[at] == '}' || last == Last::name)) {
                    out += '*';
                }
                out += spelled;
            } else {
                out += token;
            }
            last = Last::number;
            i = j;
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(c)) == 0) {
            last = Last::other;
        }
        out += c;
        ++i;
    }
    return out;
}

std::string
expr_compat::call_before_bracket(const std::string &expr,
                                 const std::function<bool(const std::string &)> &is_function) {
    const auto digit = [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; };
    const auto space = [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
    // The names ExprTk's parse_symbol calls before it looks in a symbol table:
    // its built-ins (the vararg functions among them), `not` and `if`.
    const auto calls = [&](const std::string &name) {
        return exprtk::details::is_base_function(name) || name == "if" || name == "not" ||
               is_function(name);
    };
    constexpr std::size_t kNone = std::string::npos;
    // Where the call named last starts, while a '(' may yet open it.
    std::size_t pending = kNone;
    // For each '(' still open, where the call it opened starts, or kNone.
    std::vector<std::size_t> opened;
    std::size_t i = 0;
    while (i < expr.size()) {
        const char c = expr[i];
        if (std::isalpha(static_cast<unsigned char>(c)) != 0 || c == '_') {
            const std::size_t j = symbol_token_end(expr, i);
            pending = calls(expr.substr(i, j - i)) ? i : kNone;
            i = j;
            continue;
        }
        if (digit(c) || (c == '.' && i + 1 < expr.size() && digit(expr[i + 1]))) {
            i = number_token_end(expr, i);
            if (i == std::string::npos) {
                return ""; // ExprTk reports the malformed number
            }
            pending = kNone;
            continue;
        }
        if (space(c)) { // `sin (A)` is a call
            ++i;
            continue;
        }
        if (c == '(') {
            opened.push_back(pending);
        } else if (c == ')' && !opened.empty()) {
            const std::size_t start = opened.back();
            opened.pop_back();
            std::size_t next = i + 1;
            while (next < expr.size() && space(expr[next])) {
                ++next;
            }
            if (start != kNone && next < expr.size() &&
                (expr[next] == '(' || expr[next] == '[' || expr[next] == '{')) {
                return expr.substr(start, i + 1 - start);
            }
        }
        pending = kNone;
        ++i;
    }
    return "";
}

std::string expr_compat::bracket_after_call_error(const std::string &expr,
                                                  const std::string &call) {
    return "Expression '" + expr + "': the bracket after the call '" + call +
           "' is not multiplied by it. ExprTk reads it as a second statement, and the "
           "expression's value would be that statement's alone, which drops the call and "
           "everything before it. BioNetGen rejects it as a syntax error. Write "
           "the product with '*': '" +
           call + "*(...)'.";
}

namespace {

// expr_compat::statement_form() on a text ExprTk's lexer has read.
std::string statement_form_in(exprtk::lexer::generator &lexer) {
    using token = exprtk::lexer::token;
    // As the parser's run_assemblies joins them, the two-token joins first.
    exprtk::lexer::helper::operator_joiner two(2);
    exprtk::lexer::helper::operator_joiner three(3);
    two.process(lexer);
    three.process(lexer);
    const std::size_t n = lexer.size();
    for (std::size_t i = 0; i < n; ++i) {
        const token &t = lexer[i];
        switch (t.type) {
        case token::e_assign:
        case token::e_addass:
        case token::e_subass:
        case token::e_mulass:
        case token::e_divass:
        case token::e_modass:
            return "ExprTk's assignment '" + t.value + "'";
        case token::e_swap:
            return "ExprTk's swap '<=>', an assignment";
        case token::e_eof:
            return "a statement separator ';'";
        case token::e_symbol:
            break;
        default:
            continue;
        }
        const std::string &word = t.value;
        if (word == "~") {
            return "ExprTk's multi-statement block '~'";
        }
        if (word == "[*]") {
            return "ExprTk's multi-switch '[*]'";
        }
        if (word == "null") {
            return "ExprTk's null statement";
        }
        if (word == "var") {
            return "ExprTk's variable declaration";
        }
        if (word == "const") {
            return "ExprTk's const declaration";
        }
        if (word == "assert") {
            return "ExprTk's assert statement";
        }
        if (word == "swap") {
            return "ExprTk's swap, an assignment";
        }
        if (word == "shl" || word == "shr") {
            return "ExprTk's shift operator '" + word + "'";
        }
        if (word[0] == '$') {
            return "ExprTk's special function '" + word + "'";
        }
        if (word != "if" || i + 1 >= n || lexer[i + 1].type != token::e_lbracket) {
            continue;
        }
        // ExprTk's parse_conditional_statement: after `if (` and the condition,
        // a ',' makes it the call and a ')' the statement. The condition ends
        // at the first ',' or ')' outside any bracket it opens.
        std::size_t depth = 0;
        for (std::size_t j = i + 2; j < n; ++j) {
            const token::token_type type = lexer[j].type;
            if (type == token::e_lbracket || type == token::e_lsqrbracket ||
                type == token::e_lcrlbracket) {
                ++depth;
            } else if (depth == 0 && type == token::e_comma) {
                break;
            } else if (depth == 0 && type == token::e_rbracket) {
                return "ExprTk's if statement";
            } else if (type == token::e_rbracket || type == token::e_rsqrbracket ||
                       type == token::e_rcrlbracket) {
                if (depth == 0) {
                    break; // mismatched: ExprTk reports it
                }
                --depth;
            }
        }
    }
    return "";
}

} // namespace

namespace {

// What expr_compat::statement_form() reads in a text, and whether every bracket
// the text closes is one it opened: `1) + (2` closes one it did not, and
// written in brackets is the product (1) + (2), which the text is not.
struct StatementReading {
    std::string form;
    bool closes_only_its_own = false;
};

// Whether `expr` holds no character and no word that a form statement_form()
// names is spelled with, nor one that opens a comment or a string, so that its
// brackets can be counted as written and nothing in it is such a form. Most
// rate laws are so, and need no second pass of ExprTk's lexer; any other text
// is read with it. Sets `closes_only_its_own` from the count.
bool plainly_no_statement(const std::string &expr, bool &closes_only_its_own) {
    std::size_t open = 0;
    closes_only_its_own = true;
    for (std::size_t i = 0; i < expr.size(); ++i) {
        switch (expr[i]) {
        case '~':
        case ';':
        case '$':
        case '=':
        case '[':
        case '#':
        case '\'':
            return false;
        case '/':
            if (i + 1 < expr.size() && (expr[i + 1] == '/' || expr[i + 1] == '*')) {
                return false;
            }
            break;
        case '(':
        case '{':
            ++open;
            break;
        case ')':
        case '}':
        case ']':
            if (open == 0) {
                closes_only_its_own = false;
            } else {
                --open;
            }
            break;
        default:
            break;
        }
    }
    for (const char *word : {"if", "var", "null", "assert", "const", "swap", "shl", "shr"}) {
        if (expr.find(word) != std::string::npos) {
            return false;
        }
    }
    return true;
}

StatementReading read_statements(const std::string &expr) {
    using token = exprtk::lexer::token;
    StatementReading reading;
    if (plainly_no_statement(expr, reading.closes_only_its_own)) {
        return reading;
    }
    reading.closes_only_its_own = false;
    exprtk::lexer::generator lexer;
    if (!lexer.process(expr)) {
        return reading; // ExprTk reports what its lexer refuses
    }
    std::size_t open = 0;
    reading.closes_only_its_own = true;
    for (std::size_t i = 0; i < lexer.size(); ++i) {
        const token::token_type type = lexer[i].type;
        if (type == token::e_lbracket || type == token::e_lsqrbracket ||
            type == token::e_lcrlbracket) {
            ++open;
        } else if (type == token::e_rbracket || type == token::e_rsqrbracket ||
                   type == token::e_rcrlbracket) {
            if (open == 0) {
                reading.closes_only_its_own = false;
                break;
            }
            --open;
        }
    }
    reading.form = statement_form_in(lexer);
    return reading;
}

} // namespace

std::string expr_compat::statement_form(const std::string &expr) {
    return read_statements(expr).form;
}

std::string expr_compat::statement_form_error(const std::string &expr, const std::string &form) {
    return "Expression '" + expr + "': " + form +
           " is not part of a BNGL expression. ExprTk would run it as a statement of its own "
           "language; BioNetGen rejects it as a syntax error.";
}

bool expr_compat::starts_a_word_at(const std::string &expr, std::size_t at) {
    if (at >= expr.size()) {
        return false;
    }
    const auto digit = [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; };
    const char c = expr[at];
    return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_' ||
           (c == '.' && at + 1 < expr.size() && digit(expr[at + 1]));
}

std::string expr_compat::written_against_empty_call_error(const std::string &expr,
                                                          const std::string &name) {
    return "Expression '" + expr + "': a name or number is written against '" + name +
           "()'. Without its brackets, '" + name +
           "' would read as one name with what follows it. BioNetGen rejects it as a syntax "
           "error. Write the product with '*': '" +
           name + "()*...'.";
}

// a == 0 has a closed form (issue #768): M(0, b, z) = 1, so the ratio is
// M(1, b+1, z) = sum_k z^k / (b+1)_k. For b > 0 and z > 0 every term is
// positive, so the sum carries no cancellation, where the fraction runs on at
// a = 0 (no odd numerator vanishes) and is only marginal inside |z| <= 20:
// mratio(0, 1, 20) came out 8.7e-9 off. Not quite good to rounding, since each
// term adds one: against mpmath over b up to 1e4 and z up to 2e4 the worst
// was 2.6e-13. Past the largest term, at k = z - b - 1, the terms fall faster
// than geometrically, so a term below eps of the sum ends it. A sum past the
// largest double is +inf, which is the ratio rounded; the non-finite warner
// reports it as such. The cap is reached only with b past about 5e8 and z
// near b, where the terms fall too slowly (b = 5e8 with z = b + 8.3e5 needs
// 1.06e6 terms, and its ratio is a finite e^704); the NaN then sends the call
// on to the rule above, which refuses a = 0 with 2*z > b.
//
// The inf and NaN tests are comparisons rather than isinf/isnan because the
// generated copy has to spell them that way (see mratio_is_finite), and the two
// copies are kept spelled alike.
static double mratio_a_zero_series(double b, double z) {
    double term = 1.0;
    double sum = 1.0;
    for (int k = 0; k < 1000000; ++k) {
        term *= z / (b + 1.0 + k);
        sum += term;
        if (sum > 1.7976931348623157e308) { // +inf
            return sum;
        }
        if (z < b + 1.0 + k && term <= 1.0e-17 * sum) {
            return sum;
        }
    }
    return std::numeric_limits<double>::quiet_NaN();
}

// ─── Both series summed, where the fraction loses digits (issue #1080) ───────
//
// Inside |z| <= 20 the fraction converges to the ratio, but not to all of it.
// It loses digits in proportion to how large the ratio is, about 1e-14*|R| for
// a positive z. The ratio is large there when a is tiny next to b and b < 1:
// M(a, b, z) stays near 1 while M(a+1, b+1, z) grows like e^z/b, so R reaches
// 1e8 to 1e9 as z approaches 20. mratio(-1e-12, 0.0266641568, 19.3105334) came
// out 2.235481406e8 where the ratio is 2.235481880e8. A tiny b with z near -20
// loses the same way at the other end, where R is about 1e-9. Against mpmath at
// 60 digits, over 20000 triples with |a| in [1e-15, 1e-2], b in [1e-9, 10] and
// z in (-20, 20], 210 were off by more than 1e-8, the worst by 4.4e-7.
//
// Both Kummer functions are summed directly instead, when b > 0 and |alpha| < 1:
//
//   z > 0:  alpha = a,      R = M(alpha+1, b+1, x) / M(alpha, b, x),  x = z
//   z < 0:  alpha = b - a,  R = M(alpha,   b+1, x) / M(alpha, b, x),  x = -z
//
// The second line is Kummer's transformation M(a, b, z) = e^z M(b-a, b, -z)
// applied to both functions, whose e^z factors cancel. In that box the
// numerator's terms all share one sign from the second onward, and so do the
// denominator's: (alpha)_k keeps the sign of alpha once alpha + 1 > 0, and the
// numerator's first parameter is alpha + 1 > 0 when z > 0. So the sums cancel
// only where a Kummer function is itself near zero. That is a pole or a zero of
// the ratio, where the problem is ill-conditioned whatever computes it.
//
// The denominator is summed times b, which keeps its second term alpha*x finite
// however small b is. The fraction has no such care: mratio(0.5, 1e-300, 10)
// came back as 1e-32, its Lentz floor, where the ratio is 2.1e-300.
// Nothing overflows: for |alpha| < 1 and x <= 20 the numerator is below
// (1+x)*e^x, and the denominator's terms after b add up to less than x*e^x.
//
// Measured against the same reference: none of 60000 triples drawn as above is
// off by more than 1e-8 (worst 1.0e-12, beside a pole), and none of 20000 over
// the whole box with b from 1e-300 to 1e8 (worst 2.7e-14). Placed within 1e-15
// to 1e-3 of a pole, where the fraction is off by factors, the value is the
// exact ratio at an `a` 1 to 16 ulps away, 4 or fewer in 1994 of 2193 cases.
// That error is the problem's conditioning, not the method's.
//
// The box keeps the fraction everywhere else, which is where it measured clean
// (0 of 20000 off with |a| in [1e-2, 10]): a negative integer a (BNG's) never
// enters the box, and neither does a z < 0 with b >= 1 + a.
//
// Past z = -20 the fraction's loss goes on, and grows, where 0 < b - a < 1 and
// b < 1 (see mratio_cf_is_trustworthy). That corner is in the box out to
// z = -700. There a < b, so alpha = b - a is positive and every term of both
// series is positive: nothing cancels at all. The bounds above become e^x for
// the numerator and b + alpha*x*e^x for the denominator, under the largest
// double for x <= 700. Past that the asymptotic route answers. There the branch
// it drops is about x*e^(-x)/(b - a) of the one it keeps, so it vouches for
// every b - a above about 1e-290; below that, out to z = -775 at most, the call
// is refused, where the fraction returned its Lentz floor. Against mpmath, none
// of 60000 triples with b in [1e-12, 10], |a| in [1e-15, 10] and z in
// [-2000, 0] is off by more than 1e-8 (worst 4.2e-14; the fraction was off by
// more than 1e-8 in 2605 of 20000, by up to 1.2e-2), and none of 6000 with b
// down to 1e-300 and z out to -1e9 (worst 1.2e-14). For a between 0 and b
// (issue #1793), none of 60000 with b in
// [1e-15, 1), a from 1e-300 up to b and z in [-1e7, -20] is off or refused
// (worst 2.7e-14), where before 11857 were off by more than 1e-8 and 3291
// refused. It is slower than the fraction was: about 7 us at z = -700 for the
// series and just past it for the asymptotic route, against 2 us, and the same
// 6 us by z = -5000.
//
// Near the smallest normal double the sums need two more steps (issue #1793).
// Where alpha or alpha*x is subnormal, alpha*x and the denominator's next few
// terms are formed on the subnormal grid, as multiples of 4.9e-324, and every
// later term is built from them: mratio(9.9999999999995e-311, 1e-310, -20.5)
// came out 9.6e-7 off, mratio(9.99999994e-316, 1e-315, -20) 1.7e-4 and
// mratio(5e-324, 1e-322, 10) 3.1e-3, and with a subnormal b inside the box main
// was wrong the same way. So for b < 1 the denominator is summed times 2^54
// there: b * 2^54 and (alpha * 2^54) * x are exact and normal, the sum stays
// below about 2e16 for x <= 700, and b at the same scale in the final product
// cancels it. Otherwise a subnormal b makes b * sn a subnormal product, which
// rounds on the same grid, and mratio(-6.29e-162, 5e-324, 0.52) came out 19%
// off; b is taken times 2^54 for that product alone and the quotient scaled
// back. Against mpmath, summed directly, over 15000 triples with b below
// 1e-290, |a| from 5e-324 up to 1e-3, either sign of z and |z| from 1e-14 to
// 1000, every answer is within 1e-8 of the ratio or within 1e-323 of it,
// whichever is looser, the worst at a normal ratio 9.4e-11 off; main was
// outside that at 2014 of them, by up to 0.61. 2239 are refused, every one of
// them refused or wrong on main as well.
//
// The sum stops once a term is below 1e-17 of its series' absolute sum and the
// ratio of successive terms is at most 1/2 for good. Each ratio is below
// 2*x/(k+1), so from k + 1 >= 4*x on the rest of a series is no larger than its
// last term. That is about 100 terms inside |z| <= 20 and 2800 at z = -700.
//
// The NaN test is a comparison, not isnan, for the reason given at
// mratio_is_finite: the generated copy has to spell it so, and the two copies
// are kept alike. A computed denominator of exactly zero gives an infinity,
// which is a pole rounded, and the non-finite warner reports it.
static bool mratio_series(double a, double b, double z, double *out) {
    if (!(b > 0.0) || !mratio_is_finite(b) || z == 0.0) {
        return false;
    }
    const double x = z > 0.0 ? z : -z;
    const double alpha = z > 0.0 ? a : b - a;
    const double shift = z > 0.0 ? 1.0 : 0.0;
    if (!(alpha > -1.0 && alpha < 1.0)) {
        return false;
    }
    if (!(x <= 20.0) && !(z < 0.0 && a < b && b < 1.0 && x <= 700.0)) {
        return false;
    }
    // The denominator is summed times 2^54 as well where alpha or alpha*x is
    // subnormal, which keeps its first terms off the subnormal grid (see the
    // note above). Times 1 everywhere else, which changes nothing.
    const double scale =
        b < 1.0 && alpha != 0.0 &&
                ((alpha * x > -2.2250738585072014e-308 && alpha * x < 2.2250738585072014e-308) ||
                 (alpha > -2.2250738585072014e-308 && alpha < 2.2250738585072014e-308))
            ? 18014398509481984.0
            : 1.0;
    double tn = 1.0; // a term of M(alpha + shift, b + 1, x)
    double sn = 1.0;
    double an = 1.0;
    double td = b * scale; // a term of b * M(alpha, b, x), times scale
    double sd = td;
    double ad = td;
    for (int k = 0; k < 3000; ++k) {
        tn = tn * ((alpha + shift + k) / (b + 1.0 + k)) * (x / (k + 1.0));
        if (k == 0) {
            td = (alpha * scale) * x;
        } else {
            td = td * ((alpha + k) / (b + k)) * (x / (k + 1.0));
        }
        sn += tn;
        sd += td;
        an += std::abs(tn);
        ad += std::abs(td);
        if (k + 1.0 >= 4.0 * x && std::abs(tn) <= 1.0e-17 * an && std::abs(td) <= 1.0e-17 * ad) {
            // b * sn would overflow for a b near the largest double, and sd / b
            // for a tiny one, so the division is ordered by which side of 1 b is.
            // A scaled denominator takes b at the same scale, so the two cancel.
            // Otherwise a subnormal b is taken times 2^54 first, which is exact,
            // since b * sn would round on the subnormal grid: at
            // mratio(-6.29e-162, 5e-324, 0.52) it went from 8.4e-324 to 1e-323
            // and the ratio came out 19% off. An overflow of that keeps the
            // plain order.
            double value;
            if (scale != 1.0) {
                value = (b * scale) * sn / sd;
            } else if (b < 2.2250738585072014e-308) {
                value = (b * 18014398509481984.0) * sn / sd;
                value = value <= 1.7976931348623157e308 && value >= -1.7976931348623157e308
                            ? value / 18014398509481984.0
                            : b * sn / sd;
            } else {
                value = b < 1.0 ? b * sn / sd : sn / (sd / b);
            }
            if (!(value == value)) { // NaN
                return false;
            }
            *out = value;
            return true;
        }
    }
    return false;
}

// An argument as a refusal names it: a whole number below 1e15 as an integer,
// which is how a b BNG writes, |AT-BT| + 1, reads best (-0.0 prints as -0 and
// reads back as itself), and anything else at the fewest %g digits that read
// back as the same double. std::to_string printed every one below 5e-7 as
// 0.000000, so a refusal for a subnormal b read "b=0.000000" beside a clause
// about b > 0.
static std::string mratio_arg(double v) {
    char buf[32];
    if (v == std::floor(v) && std::abs(v) < 1.0e15) {
        c_snprintf(buf, sizeof(buf), "%.0f", v);
        return buf;
    }
    for (int digits = 1; digits <= 17; ++digits) {
        c_snprintf(buf, sizeof(buf), "%.*g", digits, v);
        if (c_strtod(buf, nullptr) == v) {
            break;
        }
    }
    return buf;
}

double expr_compat::mratio(double a, double b, double z) {
    if (a == 0.0 && b > 0.0 && z > 0.0) {
        const double summed = mratio_a_zero_series(b, z);
        if (summed == summed) { // not NaN
            return summed;
        }
    }
    double series = 0.0;
    if (mratio_series(a, b, z, &series)) {
        return series;
    }
    if (!mratio_cf_is_trustworthy(a, b, z)) {
        double asymptotic = 0.0;
        if (mratio_asymptotic(a, b, z, &asymptotic)) {
            return asymptotic;
        }
        throw std::runtime_error(
            "mratio(a, b, z): the continued fraction this uses is not reliable for these "
            "arguments and would return a wrong value without saying so, and the asymptotic "
            "expansion that covers part of the rest cannot vouch for an answer here either (a=" +
            mratio_arg(a) + ", b=" + mratio_arg(b) + ", z=" + mratio_arg(z) +
            "). The fraction is reliable for b > 0, and then when a is a negative integer, "
            "when a <= 0 and z <= 0, when |z| <= 20, or when b*b >= 64*|z*a| and z is either "
            "negative or no more than half of b; but, a negative integer a aside, not past "
            "z = -20 with b < 1 and 0 < b - a < 1, nor where b and |alpha*z| are both subnormal "
            "(below 2.2250738585072014e-308) and nonzero, with alpha = a for z > 0 and b - a for "
            "z < 0. BNG builds "
            "a = -min(AT,BT), b = |AT-BT|+1 and z = -1/Keq, which is inside that region, so a "
            "model reaching this is using mratio in its own way.");
    }
    constexpr double eps = 1.0e-16;
    constexpr double tiny = 1.0e-32;
    // Safety cap so a pathological non-converging case fails loud rather
    // than hanging. BNG's reference has no cap; in practice the supported
    // parameter ranges converge in well under this bound.
    constexpr int max_iter = 100000;

    // Initialize per the modified-Lentz recipe: f_0 = q_0, but q_0 = 0
    // here, so substitute `tiny`. C_0 = f_0, D_0 = 0.
    double fsave = tiny;
    double Csave = fsave;
    double Dsave = 0.0;
    double err = 1.0 + eps;

    // Parity bookkeeping: even-indexed and odd-indexed CF terms use
    // different formulas for p_j. `odd` alternates after every step.
    //
    // This used to swap `odd` with a second flag that nothing ever read, which
    // is the same thing written at more length. It is a toggle here because the
    // generated C carries a copy of this routine (issue #451) and c2mir, the
    // frontend of the MIR JIT backend, miscompiles the swap: the JIT returned a
    // wrong number for every argument. Keeping the two spellings identical is
    // what makes this function the single source of truth for both.
    int odd = 1;
    int iodd = 0;
    int ieven = 0;
    double f = 0.0;

    int j = 0;
    while (err > eps) {
        ++j;
        if (j > max_iter) {
            throw std::runtime_error("mratio: modified-Lentz continued fraction failed to converge "
                                     "within " +
                                     std::to_string(max_iter) +
                                     " iterations "
                                     "(a=" +
                                     mratio_arg(a) + ", b=" + mratio_arg(b) +
                                     ", z=" + mratio_arg(z) + ")");
        }

        double p;
        if (j == 1) {
            p = 1.0;
        } else {
            const double den = (b + (j - 2)) * (b + (j - 1));
            double num;
            if (odd == 1) {
                ++iodd;
                num = z * (a + iodd);
            } else {
                ++ieven;
                num = z * (a - (b + (ieven - 1)));
            }
            p = num / den;
        }
        constexpr double q = 1.0;

        double D = q + p * Dsave;
        if (std::abs(D) < tiny) {
            D = tiny;
        }
        // C_1 = 1 + 1/tiny stands for infinity, so the step after it is
        // C_2 = 1 exactly. Taking p/C_1 literally added p*1e-32, with
        // p_2 = z*(a-b)/(b*(b+1)), and a b below about 1e-22 makes that
        // anything at all: mratio(-4.12, 2.4e-279, -1.45) returned 1e-32, the
        // floor, where the ratio is 8.5e-280 (issue #1080). While |p_2| is
        // below 5.5e15, 1 + p*1e-32 rounds to 1, so nothing there changes by a
        // bit; for BNG's arguments (b >= 1) passing it takes an equilibrium
        // constant below 1e-16 times the larger count, 1e-13 at a thousand
        // copies, and there it moves within rounding. A p_2 that overflowed
        // keeps the old arithmetic, which makes the NaN it always made there.
        // (Not mratio_is_finite, which stops at 1e308: a p_2 just under the
        // largest double is a ratio near 1e-308, which still wants this step.)
        double C = (j == 2 && std::abs(p) <= 1.7976931348623157e308) ? q : q + p / Csave;
        if (std::abs(C) < tiny) {
            C = tiny;
        }
        D = 1.0 / D;

        const double Delta = C * D;
        f = Delta * fsave;
        err = std::abs(Delta - 1.0);

        fsave = f;
        Csave = C;
        Dsave = D;
        odd = 1 - odd;
    }
    return f;
}

// ─── Non-finite return diagnostic ─────────────────────────────────────────────
//
// Custom functions handed to ExprTk that return nan/inf produce silent
// propagation through every downstream expression — exactly how issue #42
// went undiagnosed for so long (mratio overflowed to nan, and U1_U0 /
// C_mean / C_sdev / C_theory all just became nan with no logging).
//
// This helper traps the next such bug by stamping a one-time warning on
// stderr whenever a registered function returns a non-finite value, then
// deduplicating by (function name + argument bit-pattern) so that a
// long-running ODE that repeatedly evaluates the same bad input prints
// once rather than once-per-step. Argument bits are compared verbatim
// (no value equality), so nan-valued inputs deduplicate cleanly.
//
// Lives on ExprTkEvaluator::Impl; each adapter holds a back-pointer that
// is null only in default-constructed temporaries.
class NonFiniteWarningSet {
  public:
    void warn_if_nonfinite(const char *fname, std::initializer_list<double> args, double result) {
        if (muted || std::isfinite(result)) {
            return;
        }
        std::string key(fname);
        for (double a : args) {
            std::uint64_t bits;
            std::memcpy(&bits, &a, sizeof(bits));
            char buf[20];
            std::snprintf(buf, sizeof(buf), ":%016llx", static_cast<unsigned long long>(bits));
            key.append(buf);
        }
        if (!seen_.insert(std::move(key)).second) {
            return;
        }
        std::cerr << "bngsim: warning: '" << fname << "(";
        const char *sep = "";
        for (double a : args) {
            std::cerr << sep << a;
            sep = ", ";
        }
        std::cerr << ")' returned " << result
                  << "; the value will propagate through any expression that "
                     "references this call. Further occurrences with the same "
                     "arguments will be silent."
                  << std::endl;
    }

    // Set while an expression is probed at times of the caller's choosing
    // (evaluate_over_times): a value that is not finite there is not one the
    // run computed, and is neither reported nor remembered as reported.
    bool muted = false;

  private:
    std::unordered_set<std::string> seen_;
};

// ─── ExprTk custom function adapters ─────────────────────────────────────────
//
// ExprTk requires inheriting from ifunction for custom functions. Each
// adapter holds a back-pointer to a NonFiniteWarningSet so a function
// that returns nan/inf is surfaced once on stderr instead of silently
// propagating (issue #42 follow-up).

// 3-arg: mratio(a, b, z)
template <typename T> struct MratioFunction : public exprtk::ifunction<T> {
    NonFiniteWarningSet *warner = nullptr;
    MratioFunction() : exprtk::ifunction<T>(3) {
        exprtk::ifunction<T>::allow_zero_parameters() = false;
    }
    T operator()(const T &a, const T &b, const T &z) override {
        const double da = static_cast<double>(a);
        const double db = static_cast<double>(b);
        const double dz = static_cast<double>(z);
        const double r = expr_compat::mratio(da, db, dz);
        if (warner) {
            warner->warn_if_nonfinite("mratio", {da, db, dz}, r);
        }
        return static_cast<T>(r);
    }
};

// 1-arg aliases for backward compat
template <typename T> struct LnFunction : public exprtk::ifunction<T> {
    NonFiniteWarningSet *warner = nullptr;
    LnFunction() : exprtk::ifunction<T>(1) {}
    T operator()(const T &x) override {
        const double dx = static_cast<double>(x);
        const double r = std::log(dx);
        if (warner) {
            warner->warn_if_nonfinite("ln", {dx}, r);
        }
        return static_cast<T>(r);
    }
};

template <typename T> struct RintFunction : public exprtk::ifunction<T> {
    NonFiniteWarningSet *warner = nullptr;
    RintFunction() : exprtk::ifunction<T>(1) {}
    T operator()(const T &x) override {
        const double dx = static_cast<double>(x);
        // BNG's floor(x + 0.5), not std::round (issue #771): the two differ at
        // every negative half, where std::round goes away from zero.
        const double r = expr_compat::rint(dx);
        if (warner) {
            warner->warn_if_nonfinite("rint", {dx}, r);
        }
        return static_cast<T>(r);
    }
};

// round(x): std::round, a half away from zero — the C `round` codegen emits.
// ExprTk's own round is floor(x + 0.5), or ceil(x - 0.5) below zero, and that
// addition can itself round: it gave round(0.49999999999999994) = 1 and
// round(2^52 + 1) = 2^52 + 2 while codegen gave 0 and 2^52 + 1 (issue #684).
// configure_parser() disables the builtin so this one is the `round` parsed.
template <typename T> struct RoundFunction : public exprtk::ifunction<T> {
    RoundFunction() : exprtk::ifunction<T>(1) {}
    T operator()(const T &x) override { return static_cast<T>(std::round(static_cast<double>(x))); }
};

template <typename T> struct SignFunction : public exprtk::ifunction<T> {
    NonFiniteWarningSet *warner = nullptr;
    SignFunction() : exprtk::ifunction<T>(1) {}
    T operator()(const T &x) override {
        const double dx = static_cast<double>(x);
        const double r = (dx > 0.0) ? 1.0 : ((dx < 0.0) ? -1.0 : 0.0);
        if (warner) {
            warner->warn_if_nonfinite("sign", {dx}, r);
        }
        return static_cast<T>(r);
    }
};

// tgamma(x) = Γ(x); the SBML loader emits ``tgamma((n)+1)`` for MathML
// factorial(n) (ExprTk has no gamma builtin). std::tgamma matches the C
// library form native codegen emits, so interpreted and codegen agree.
template <typename T> struct TgammaFunction : public exprtk::ifunction<T> {
    NonFiniteWarningSet *warner = nullptr;
    TgammaFunction() : exprtk::ifunction<T>(1) {}
    T operator()(const T &x) override {
        const double dx = static_cast<double>(x);
        const double r = std::tgamma(dx);
        if (warner) {
            warner->warn_if_nonfinite("tgamma", {dx}, r);
        }
        return static_cast<T>(r);
    }
};

// 0-arg: time() — reads from a bound double*. No warner: the simulator
// owns the time pointer and a non-finite t would be a higher-level bug
// flagged by the integrator, not by this layer.
template <typename T> struct TimeFunction : public exprtk::ifunction<T> {
    double *time_ptr = nullptr;
    TimeFunction() : exprtk::ifunction<T>(0) {
        exprtk::ifunction<T>::allow_zero_parameters() = true;
    }
    T operator()() override { return time_ptr ? static_cast<T>(*time_ptr) : T(0); }
};

// ─── SBML distrib draws (issue #2351) ────────────────────────────────────────
//
// The twelve functions of the SBML Level 3 Distributions package (Version 1,
// Release 1, Table 1), named `distrib_<name>` as BNG3's SBML reader writes
// them. A call draws a random number from the stream a run keeps for its events
// (the one SSA, PSA and ODE already draw from to break a tie between
// simultaneous events), which the simulator hands the evaluator for the length
// of the run (set_event_rng). So a draw is legal only where a run evaluates the
// expression once per firing, with that stream at hand: an event assignment.
// The functions live in a symbol table of their own (Impl::draw_table) that an
// expression is compiled against only when it is an event assignment
// (compile_event_assignment), so a call anywhere else does not compile: the
// refusal holds whatever the text looks like, and compile() names the function
// in its error where it can find it (drawn_function_in).
//
// Arguments, as the specification defines them. Two more than a function's own
// truncate it to [min, max): `min` is inclusive, `max` is exclusive for the
// continuous distributions and inclusive for binomial and poisson, and either
// may be infinite. One-argument cauchy and laplace take the scale, with
// location 0. lognormal(mean, stdev) is exp of normal(mean, stdev), the mean
// and standard deviation of the underlying normal.
//
// A draw comes from the <random> distribution of the same name where the
// standard library has one, and from the inverse CDF of a uniform draw where it
// does not (laplace, rayleigh). A truncated draw is drawn again until it falls
// in its bounds. The C++ standard fixes the engine's output but not how a
// distribution turns it into a value, so equal seeds give equal draws on one
// build, not across standard libraries.
//
// Arguments outside a distribution's domain (a negative standard deviation, a
// probability above 1, a non-integer number of trials, bounds that hold no
// value), and a draw that is not finite, throw, naming the call: the run is
// refused rather than handed a NaN or an infinity.

namespace {

enum class Distrib {
    Normal,
    Uniform,
    Bernoulli,
    Binomial,
    Cauchy,
    Chisquare,
    Exponential,
    Gamma,
    Laplace,
    Lognormal,
    Poisson,
    Rayleigh,
};

struct DistribSpec {
    const char *name;
    Distrib kind;
    // ExprTk parameter sequences, one per argument count the specification
    // allows ("T" is one scalar). ExprTk refuses any other count at compile.
    const char *sequences;
    // The arguments of the untruncated form; a call with two more is
    // truncated. cauchy and laplace also take one, the scale.
    std::size_t own_args;
    bool discrete;
};

constexpr DistribSpec kDistribSpecs[] = {
    {"distrib_normal", Distrib::Normal, "TT|TTTT", 2, false},
    {"distrib_uniform", Distrib::Uniform, "TT", 2, false},
    {"distrib_bernoulli", Distrib::Bernoulli, "T", 1, true},
    {"distrib_binomial", Distrib::Binomial, "TT|TTTT", 2, true},
    {"distrib_cauchy", Distrib::Cauchy, "T|TT|TTTT", 2, false},
    {"distrib_chisquare", Distrib::Chisquare, "T|TTT", 1, false},
    {"distrib_exponential", Distrib::Exponential, "T|TTT", 1, false},
    {"distrib_gamma", Distrib::Gamma, "TT|TTTT", 2, false},
    {"distrib_laplace", Distrib::Laplace, "T|TT|TTTT", 2, false},
    {"distrib_lognormal", Distrib::Lognormal, "TT|TTTT", 2, false},
    {"distrib_poisson", Distrib::Poisson, "T|TTT", 1, true},
    {"distrib_rayleigh", Distrib::Rayleigh, "T|TTT", 1, false},
};

// The first `distrib_*` function `text` calls, or nullptr: a name standing as
// a whole identifier with a bracket after it. ExprTk's strings ('...') and
// comments (#, // and /* */) are skipped, and a number is read as ExprTk reads
// one, so `2distrib_normal(0, 1)` (two times a draw) is found. A name for
// which `is_own` holds is the model's own symbol, read with a bracket, not a
// draw.
const char *drawn_function_in(const std::string &text,
                              const std::function<bool(const std::string &)> &is_own = {}) {
    auto is_digit = [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; };
    auto starts = [](char c) {
        return std::isalpha(static_cast<unsigned char>(c)) != 0 || c == '_';
    };
    auto continues = [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_' || c == '.';
    };
    const std::size_t n = text.size();
    // Past the blanks and comments from `i`.
    auto skip_gap = [&](std::size_t i) {
        while (i < n) {
            if (std::isspace(static_cast<unsigned char>(text[i])) != 0) {
                ++i;
            } else if (text[i] == '#' || text.compare(i, 2, "//") == 0) {
                const std::size_t eol = text.find('\n', i);
                i = eol == std::string::npos ? n : eol + 1;
            } else if (text.compare(i, 2, "/*") == 0) {
                const std::size_t close = text.find("*/", i + 2);
                i = close == std::string::npos ? n : close + 2;
            } else {
                break;
            }
        }
        return i;
    };
    std::size_t i = 0;
    while ((i = skip_gap(i)) < n) {
        const char c = text[i];
        if (c == '\'') {
            const std::size_t close = text.find('\'', i + 1);
            i = close == std::string::npos ? n : close + 1;
        } else if (is_digit(c) || (c == '.' && i + 1 < n && is_digit(text[i + 1]))) {
            // digits [. digits] [e|E [+|-] digits]
            while (i < n && is_digit(text[i])) {
                ++i;
            }
            if (i < n && text[i] == '.') {
                ++i;
                while (i < n && is_digit(text[i])) {
                    ++i;
                }
            }
            if (i < n && (text[i] == 'e' || text[i] == 'E')) {
                std::size_t j = i + 1;
                if (j < n && (text[j] == '+' || text[j] == '-')) {
                    ++j;
                }
                if (j < n && is_digit(text[j])) {
                    i = j;
                    while (i < n && is_digit(text[i])) {
                        ++i;
                    }
                }
            }
        } else if (starts(c)) {
            const std::size_t start = i;
            while (i < n && continues(text[i])) {
                ++i;
            }
            const std::size_t after = skip_gap(i);
            if (after < n && text[after] == '(') {
                const std::string word = text.substr(start, i - start);
                for (const DistribSpec &spec : kDistribSpecs) {
                    if (word == spec.name && !(is_own && is_own(word))) {
                        return spec.name;
                    }
                }
            }
        } else {
            ++i;
        }
    }
    return nullptr;
}

// A truncated draw is drawn again at most this many times before the call is
// refused for bounds that hold too little of the distribution. A draw takes
// tens of nanoseconds, so the refusal comes within a fraction of a second.
constexpr int kDistribMaxTries = 1000000;

// 2^53, the largest count a double holds with every whole number below it:
// the Poisson rate's bound.
constexpr double kDistribMaxWhole = 9007199254740992.0;
// 2^48: the gamma sampler's spread is 1% too wide by a shape of 2^52 and 10%
// at 2^53, and sound at 2^48; binomial trials split by two gamma draws.
constexpr double kDistribMaxShape = 281474976710656.0;

// A binomial(n, p) draw by Knuth's recursion (TAOCP vol. 2, 3.4.1, F): the
// a-th smallest of n uniforms is Y ~ beta(a, n + 1 - a); the count below p is
// binomial(a - 1, p/Y) if Y >= p, and a + binomial(n - a, (p - Y)/(1 - Y))
// otherwise. Each step halves n, and from 64 down the uniforms are counted.
// Not std::binomial_distribution: libc++'s finds its mode's probability from
// differences of lgamma, and past ~1e6 trials it sometimes walks n/2 steps and
// returns 0 (about 3 draws in 1000 at 2^40 trials, p = 1/2).
double binomial_draw(double n, double p, std::mt19937_64 &rng) {
    double count = 0.0;
    while (n > 64.0) {
        const double a = std::floor(n / 2.0) + 1.0;
        const double b = n - a + 1.0;
        const double ga = std::gamma_distribution<double>(a, 1.0)(rng);
        const double gb = std::gamma_distribution<double>(b, 1.0)(rng);
        const double y = ga / (ga + gb);
        if (y >= p) {
            n = a - 1.0;
            p = p / y;
        } else {
            count += a;
            n = b - 1.0;
            p = (p - y) / (1.0 - y);
        }
    }
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (int i = 0; i < static_cast<int>(n); ++i) {
        count += uniform(rng) < p ? 1.0 : 0.0;
    }
    return count;
}

std::string distrib_call(const DistribSpec &spec, const std::vector<double> &a) {
    std::string s = std::string(spec.name) + "(";
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += (i ? ", " : "") + mratio_arg(a[i]);
    }
    return s + ")";
}

double draw_distrib(const DistribSpec &spec, const std::vector<double> &a, std::mt19937_64 &rng) {
    const std::size_t n = a.size();
    const bool truncated = n == spec.own_args + 2;
    const std::size_t own = truncated ? n - 2 : n;
    auto refuse = [&](const std::string &why) {
        return std::runtime_error(distrib_call(spec, a) + ": " + why);
    };
    for (std::size_t i = 0; i < own; ++i) {
        if (!std::isfinite(a[i])) {
            throw refuse("its arguments must be finite");
        }
    }
    auto uniform01 = [&rng]() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); };
    std::function<double()> one;
    switch (spec.kind) {
    case Distrib::Normal:
    case Distrib::Lognormal: {
        const double mean = a[0], sd = a[1];
        if (sd < 0.0) {
            throw refuse("the standard deviation must not be negative");
        }
        const bool log = spec.kind == Distrib::Lognormal;
        if (sd == 0.0) {
            one = [mean, log]() { return log ? std::exp(mean) : mean; };
        } else if (log) {
            one = [&rng, mean, sd]() { return std::lognormal_distribution<double>(mean, sd)(rng); };
        } else {
            one = [&rng, mean, sd]() { return std::normal_distribution<double>(mean, sd)(rng); };
        }
        break;
    }
    case Distrib::Uniform: {
        const double lo = a[0], hi = a[1];
        if (lo > hi) {
            throw refuse("min must not be greater than max");
        }
        one = [&rng, lo, hi]() {
            return lo == hi ? lo : std::uniform_real_distribution<double>(lo, hi)(rng);
        };
        break;
    }
    case Distrib::Bernoulli: {
        const double p = a[0];
        if (p < 0.0 || p > 1.0) {
            throw refuse("the probability must be in [0, 1]");
        }
        one = [&rng, p]() { return std::bernoulli_distribution(p)(rng) ? 1.0 : 0.0; };
        break;
    }
    case Distrib::Binomial: {
        const double trials = a[0], p = a[1];
        if (trials < 0.0 || trials != std::floor(trials) || trials > kDistribMaxShape) {
            throw refuse("the number of trials must be a whole number from 0 to 2^48");
        }
        if (p < 0.0 || p > 1.0) {
            throw refuse("the probability of success must be in [0, 1]");
        }
        one = [&rng, trials, p]() { return binomial_draw(trials, p, rng); };
        break;
    }
    case Distrib::Cauchy:
    case Distrib::Laplace: {
        const double location = own == 1 ? 0.0 : a[0];
        const double scale = own == 1 ? a[0] : a[1];
        if (!(scale > 0.0)) {
            throw refuse("the scale must be positive");
        }
        if (spec.kind == Distrib::Cauchy) {
            one = [&rng, location, scale]() {
                return std::cauchy_distribution<double>(location, scale)(rng);
            };
        } else {
            // Inverse CDF: F(x) = exp((x - location)/scale)/2 below the
            // location, 1 - exp(-(x - location)/scale)/2 from it up. u = 0
            // would give -inf, so it is drawn again.
            one = [uniform01, location, scale]() {
                double u = uniform01();
                while (u == 0.0) {
                    u = uniform01();
                }
                return u < 0.5 ? location + scale * std::log(2.0 * u)
                               : location - scale * std::log(2.0 * (1.0 - u));
            };
        }
        break;
    }
    case Distrib::Chisquare: {
        const double dof = a[0];
        // Past 2^48 the sampler's spread is wrong; past ~1e307 it never returns.
        if (!(dof > 0.0) || dof > kDistribMaxShape) {
            throw refuse("the degrees of freedom must be positive, at most 2^48");
        }
        one = [&rng, dof]() { return std::chi_squared_distribution<double>(dof)(rng); };
        break;
    }
    case Distrib::Exponential: {
        const double rate = a[0];
        if (!(rate > 0.0)) {
            throw refuse("the rate must be positive");
        }
        one = [&rng, rate]() { return std::exponential_distribution<double>(rate)(rng); };
        break;
    }
    case Distrib::Gamma: {
        const double shape = a[0], scale = a[1];
        // Past 2^48 the sampler's spread is wrong; past ~1e307 it never returns.
        if (!(shape > 0.0) || !(scale > 0.0) || shape > kDistribMaxShape) {
            throw refuse("the shape and the scale must be positive, the shape at most 2^48");
        }
        one = [&rng, shape, scale]() { return std::gamma_distribution<double>(shape, scale)(rng); };
        break;
    }
    case Distrib::Poisson: {
        const double rate = a[0];
        // 2^53: past it a double no longer holds every whole number, and past
        // 2^63 the draw no longer fits the sampler's integer type.
        if (rate < 0.0 || rate > kDistribMaxWhole) {
            throw refuse("the rate must be from 0 to 2^53");
        }
        one = [&rng, rate]() {
            return rate == 0.0
                       ? 0.0
                       : static_cast<double>(std::poisson_distribution<long long>(rate)(rng));
        };
        break;
    }
    case Distrib::Rayleigh: {
        const double scale = a[0];
        if (!(scale > 0.0)) {
            throw refuse("the scale must be positive");
        }
        // Inverse CDF: F(x) = 1 - exp(-x^2/(2 scale^2)); 1 - u is in (0, 1].
        one = [uniform01, scale]() {
            return scale * std::sqrt(-2.0 * std::log(1.0 - uniform01()));
        };
        break;
    }
    }
    if (!truncated) {
        const double x = one();
        if (!std::isfinite(x)) {
            // A bounded distribution whose arguments overflow a double, such
            // as uniform(-1e308, 1e308) or lognormal(1000, 1).
            throw refuse("the draw is not a finite number");
        }
        return x;
    }
    const double lo = a[n - 2], hi = a[n - 1];
    if (std::isnan(lo) || std::isnan(hi)) {
        throw refuse("min and max must not be NaN");
    }
    if (spec.discrete) {
        if (!(std::ceil(lo) <= std::floor(hi))) {
            throw refuse("[min, max] must hold a whole number");
        }
    } else if (!(lo < hi)) {
        throw refuse("min must be less than max");
    }
    for (int tries = 0; tries < kDistribMaxTries; ++tries) {
        const double x = one();
        if (!std::isfinite(x)) {
            throw refuse("the draw is not a finite number");
        }
        if (x >= lo && (spec.discrete ? x <= hi : x < hi)) {
            return x;
        }
    }
    throw refuse("no draw in " + std::to_string(kDistribMaxTries) +
                 " fell between min and max, which hold too little of the distribution");
}

// The function ExprTk calls for one `distrib_*` name. `rng` points at the
// evaluator's slot for the run's event stream (Impl::event_rng).
template <typename T> struct DistribFunction : public exprtk::igeneric_function<T> {
    using parameter_list_t = typename exprtk::igeneric_function<T>::parameter_list_t;
    using generic_type = typename exprtk::igeneric_function<T>::generic_type;
    using scalar_t = typename generic_type::scalar_view;

    const DistribSpec &spec;
    std::mt19937_64 *const *rng;

    DistribFunction(const DistribSpec &s, std::mt19937_64 *const *slot)
        : exprtk::igeneric_function<T>(s.sequences), spec(s), rng(slot) {
        // Every call draws anew: ExprTk folds a call with constant arguments
        // to its value only where the function has no side effects.
        exprtk::igeneric_function<T>::has_side_effects() = true;
    }

    // A function of one parameter sequence is called with the arguments...
    T operator()(parameter_list_t params) override { return draw(params); }
    // ...and one of several ('|') with the index of the sequence matched too.
    T operator()(const std::size_t &, parameter_list_t params) override { return draw(params); }

    T draw(parameter_list_t params) {
        std::vector<double> args(params.size());
        for (std::size_t i = 0; i < params.size(); ++i) {
            args[i] = static_cast<double>(scalar_t(params[i])());
        }
        if (*rng == nullptr) {
            throw std::runtime_error(distrib_call(spec, args) +
                                     ": a draw takes its number from a running simulation's "
                                     "event stream, and none is running");
        }
        return static_cast<T>(draw_distrib(spec, args, **rng));
    }
};

} // namespace

// Adapter for std::function-based custom functions (0-3 args). The
// user-supplied function name is stored so the warning message can
// identify the offender — define_function() copies it from the
// registration argument.
template <typename T> struct StdFunc0Adapter : public exprtk::ifunction<T> {
    std::function<double()> fn;
    NonFiniteWarningSet *warner = nullptr;
    std::string fname;
    StdFunc0Adapter(std::function<double()> f) : exprtk::ifunction<T>(0), fn(std::move(f)) {
        exprtk::ifunction<T>::allow_zero_parameters() = true;
    }
    T operator()() override {
        const double r = fn();
        if (warner) {
            warner->warn_if_nonfinite(fname.c_str(), {}, r);
        }
        return static_cast<T>(r);
    }
};

template <typename T> struct StdFunc1Adapter : public exprtk::ifunction<T> {
    std::function<double(double)> fn;
    NonFiniteWarningSet *warner = nullptr;
    std::string fname;
    StdFunc1Adapter(std::function<double(double)> f) : exprtk::ifunction<T>(1), fn(std::move(f)) {}
    T operator()(const T &x) override {
        const double dx = static_cast<double>(x);
        const double r = fn(dx);
        if (warner) {
            warner->warn_if_nonfinite(fname.c_str(), {dx}, r);
        }
        return static_cast<T>(r);
    }
};

template <typename T> struct StdFunc2Adapter : public exprtk::ifunction<T> {
    std::function<double(double, double)> fn;
    NonFiniteWarningSet *warner = nullptr;
    std::string fname;
    StdFunc2Adapter(std::function<double(double, double)> f)
        : exprtk::ifunction<T>(2), fn(std::move(f)) {}
    T operator()(const T &x, const T &y) override {
        const double dx = static_cast<double>(x);
        const double dy = static_cast<double>(y);
        const double r = fn(dx, dy);
        if (warner) {
            warner->warn_if_nonfinite(fname.c_str(), {dx, dy}, r);
        }
        return static_cast<T>(r);
    }
};

template <typename T> struct StdFunc3Adapter : public exprtk::ifunction<T> {
    std::function<double(double, double, double)> fn;
    NonFiniteWarningSet *warner = nullptr;
    std::string fname;
    StdFunc3Adapter(std::function<double(double, double, double)> f)
        : exprtk::ifunction<T>(3), fn(std::move(f)) {}
    T operator()(const T &x, const T &y, const T &z) override {
        const double dx = static_cast<double>(x);
        const double dy = static_cast<double>(y);
        const double dz = static_cast<double>(z);
        const double r = fn(dx, dy, dz);
        if (warner) {
            warner->warn_if_nonfinite(fname.c_str(), {dx, dy, dz}, r);
        }
        return static_cast<T>(r);
    }
};

// ─── ExprTk implementation (pimpl) ───────────────────────────────────────────

// ─── Name remapping ──────────────────────────────────────────────────────────
//
// Two transparent transformations bridge BNG identifier conventions onto
// ExprTk's identifier rules:
//
//   1. Underscore-prefixed names: ExprTk rejects identifiers starting with
//      '_'. BNG built-ins use _pi, _e, _NA, etc. We map "_X" → "u_X" on
//      registration and rewrite the same tokens in compiled expressions.
//      This mapping is unconditional (no built-in ExprTk symbol starts with
//      '_'), so the rewrite is safe to apply token-by-token in expressions.
//
//   2. ExprTk reserved-word collisions: ExprTk rejects add_variable() for
//      names matching its reserved-word/reserved-symbol lists (e.g., a BNG
//      parameter literally named `const`, `true`, `false`). We register the
//      user's variable under "r_<name>" and rewrite references in compiled
//      expressions. Unlike (1) this rewrite is *conditional* — built-in
//      functions like `sin`, `if`, `time` must remain literal tokens — so
//      we only rewrite identifiers that were actually mangled at
//      registration. The mangling map is per-evaluator and lives on Impl.

static const std::unordered_set<std::string> &exprtk_reserved_identifiers() {
    static const std::unordered_set<std::string> reserved = [] {
        std::unordered_set<std::string> names;
        names.reserve(exprtk::details::reserved_words_size +
                      exprtk::details::reserved_symbols_size);
        for (std::size_t i = 0; i < exprtk::details::reserved_words_size; ++i) {
            names.insert(exprtk::details::reserved_words[i]);
        }
        for (std::size_t i = 0; i < exprtk::details::reserved_symbols_size; ++i) {
            names.insert(exprtk::details::reserved_symbols[i]);
        }
        return names;
    }();
    return reserved;
}

static const std::unordered_set<std::string> &bngsim_exprtk_aliases() {
    static const std::unordered_set<std::string> aliases = {"ln", "rint", "sign", "mratio", "time"};
    return aliases;
}

// Registration keys occupied by bngsim's built-in constants. init_builtins()
// registers each "_X" constant (Planck's `_h`, Avogadro's `_NA`, …) under the
// ExprTk key "u_X" because ExprTk rejects a leading '_'. A user parameter
// named literally "u_h" / "u_pi" / … maps to that same key (it does not start
// with '_', so compute_registration_name() would leave it unchanged) and
// would collide with the constant slot at registration (GH #90: Chitnis2012
// / BIOMD0000000950 has a parameter `u_h`). Treat these keys as reserved so
// such names take the r_ mangling path like any other reserved-word collision.
// Must stay in sync with the "_X" constants registered in init_builtins().
static const std::unordered_set<std::string> &bngsim_remapped_constant_keys() {
    static const std::unordered_set<std::string> keys = {"u_pi", "u_e", "u_kB", "u_NA",
                                                         "u_R",  "u_h", "u_F"};
    return keys;
}

bool expr_compat::is_exprtk_reserved(const std::string &name) {
    // Names that, if registered as a user variable, would collide with
    // a name already taken by the symbol table. Two sources:
    //
    //   1. ExprTk's current reserved_words[] + reserved_symbols[] lists,
    //      read directly from the vendored upstream header so bumps cannot
    //      silently drift away from our mangling assumptions.
    //
    //   2. bngsim-specific function aliases registered in
    //      ExprTkEvaluator::Impl::init_builtins() (`ln`, `rint`, `sign`,
    //      `mratio`, `time`). ExprTk would reject add_variable() on any
    //      of these once the function is registered, but the names are
    //      not on ExprTk's reserved_symbols[] list, so we have to track
    //      them here ourselves. BNG2.pl's parser already rejects
    //      `ln`/`rint`/`mratio`/`time` as *parameter* names upstream, but
    //      it accepts an *observable* named `time`, so models reaching
    //      bngsim via `generate_network` can hit the `sign` and `time`
    //      collisions in practice. We mangle all five for symmetry and to
    //      handle hand-crafted .net inputs. A mangled `time` stays the
    //      clock in call form (`time()`); see is_zero_arg_builtin (#776).
    //
    //   3. The registration keys bngsim's built-in constants occupy after the
    //      unconditional "_X" → "u_X" remap (`u_pi`, …, `u_h`, `u_F`). A user
    //      parameter named literally `u_h` would otherwise alias Planck's
    //      constant slot and fail to register (GH #90).
    //
    // Comparison is exact (case-sensitive) because we build with
    // exprtk_disable_caseinsensitivity, so e.g. `Const` is not reserved.
    const auto &exprtk_reserved = exprtk_reserved_identifiers();
    const auto &bngsim_aliases = bngsim_exprtk_aliases();
    const auto &constant_keys = bngsim_remapped_constant_keys();
    return exprtk_reserved.find(name) != exprtk_reserved.end() ||
           bngsim_aliases.find(name) != bngsim_aliases.end() ||
           constant_keys.find(name) != constant_keys.end();
}

// Unconditional leading-underscore remap "_X" → "u_X" (see expr_compat.hpp).
std::string expr_compat::remap_name(const std::string &name) {
    if (!name.empty() && name[0] == '_') {
        return "u_" + name.substr(1);
    }
    return name;
}

// Compute the symbol-table key for `name` at registration time.
// Combines the unconditional underscore remap with reserved-word mangling.
std::string expr_compat::compute_registration_name(const std::string &name) {
    std::string underscore_mapped = remap_name(name);
    if (underscore_mapped != name) {
        return underscore_mapped;
    }
    if (is_exprtk_reserved(name)) {
        return "r_" + name;
    }
    return name;
}

struct ExprTkEvaluator::Impl {
    using SymbolTable = exprtk::symbol_table<double>;
    using Expression = exprtk::expression<double>;
    using Parser = exprtk::parser<double>;

    SymbolTable symbol_table;
    // The parser belongs to THIS evaluator and to no other (issue #257), and is
    // built on first compile rather than in the constructor.
    //
    // It used to be a shared_ptr handed to every clone, with a mutex alongside
    // it, because compile() is not reentrant: it drives a lexer, a token scanner
    // and an error list that all live in the parser, so two threads compiling
    // through one parser corrupt each other (issue #201 — SIGSEGV/SIGABRT/SIGBUS,
    // or an ERR244 "unregistered symbol" when one compile's symbol resolution is
    // clobbered by another). Serializing compile() was necessary but not
    // sufficient, and the residue was the ~10% flake in
    // test_expression_parser_thread_safety.py: exprtk's compile() ends with
    //
    //     symtab_store_.symtab_list_ = expr.get_symbol_table_list();
    //
    // and never clears it, so the parser holds a strong handle on the symbol
    // table of the last expression compiled through it. symbol_table's refcount
    // is a plain std::size_t. Two evaluators behind one parser therefore means
    // thread B's compile (inside the mutex) dropping thread A's symbol table
    // while thread A churns that same counter outside it — in
    // register_symbol_table() below, in the growth of `expressions`, and in its
    // own destructor. A lost update runs clear() on a symbol table whose
    // variable addresses are already baked into A's compiled nodes, and the
    // crash surfaces wherever the corrupted heap is next touched: the reported
    // one is a malloc freelist trap (SIGTRAP) in an unrelated allocation.
    //
    // Nothing about that was fixable with another lock, because the counter is
    // touched on paths no evaluator API sees (vector growth, destruction). What
    // is fixable is the sharing, and the sharing bought nothing: NetworkModel's
    // default constructor builds an evaluator that clone() immediately replaces,
    // so the parser construction the sharing "saved" was being paid and
    // discarded on every clone anyway. Lazy construction genuinely saves it.
    //
    // Still NOT a hot path: evaluate() reads `expressions` and never touches the
    // parser, so the integration loop is unaffected. Compilation happens at
    // build, at clone, and in the lazy memos in model.cpp.
    std::unique_ptr<Parser> parser;
    std::vector<Expression> expressions;

    // Cached preprocessed expression strings for efficient clone().
    // Indexed in parallel with `expressions`.
    std::vector<std::string> preprocessed_strings;
    // What compile_preprocessed_shared() compiled in place of the string, by
    // expression id (issue #1669).
    std::unordered_map<int, std::string> shared_programs;

    // Owned custom function objects (must outlive the symbol table)
    MratioFunction<double> mratio_func;
    LnFunction<double> ln_func;
    RintFunction<double> rint_func;
    RoundFunction<double> round_func;
    SignFunction<double> sign_func;
    TgammaFunction<double> tgamma_func;
    TimeFunction<double> time_func;

    // The distrib draws (issue #2351), in a table of their own that only an
    // event assignment is compiled against, and the slot for the run's event
    // stream they draw from (nullptr outside a run).
    std::mt19937_64 *event_rng = nullptr;
    std::vector<std::unique_ptr<DistribFunction<double>>> draw_funcs;
    // Built on the first text that calls a draw: most models never do, and
    // building it with the built-ins made every evaluator, and so every
    // clone, measurably slower to construct.
    std::unique_ptr<SymbolTable> draw_table;
    // Set by compile_event_assignment() for the one compile it makes.
    bool draws_allowed = false;
    // The ids of the compiled expressions that call a draw.
    std::unordered_set<int> drawing_expressions;

    // User-registered custom functions (owned, heap-allocated)
    std::vector<std::unique_ptr<exprtk::ifunction<double>>> user_functions;

    // Diagnostic state: every custom-function adapter carries a back-pointer
    // to this set, so a function that returns nan/inf gets one warning on
    // stderr the first time a given (name, args) tuple misbehaves. Per
    // evaluator (no globals); not copied across clone_empty().
    NonFiniteWarningSet nonfinite_warner;

    // Names that were mangled at registration to avoid ExprTk reserved-word
    // collisions (key: original BNG name, value: ExprTk symbol-table key).
    // Underscore-prefixed names (e.g., _pi) are NOT recorded here — they
    // remap unconditionally via compute_registration_name() in both
    // directions, so no per-evaluator state is needed.
    std::unordered_map<std::string, std::string> mangled_user_names;

    // BNG-source names registered as scalar variables/constants on this
    // evaluator (i.e., everything that went through define_variable /
    // add_remapped_constant). Used by strip_empty_parens() to rewrite
    // `obs()` → `obs` for observable references that the BNG parser
    // accepts (Expression.pm:870-927 — Observable as zero-arg call) but
    // ExprTk's grammar would reject as `obs * ()`.
    std::unordered_set<std::string> scalar_variable_names;

    // print_ahead()'s prints, by text, for the compiles that follow it, until
    // forget_ahead() or a name is registered.
    std::unordered_map<std::string, std::string> ahead;

    // ExprTk's dependency collector reports constants from the symbol table
    // alongside variables. Keep their registration keys so dependency queries
    // can return only model variables, as the public interface promises.
    std::unordered_set<std::string> constant_symbol_names;

    // Built-in functions that take no arguments. Their call form `name()` means
    // the built-in even when the model declares a scalar of the same name,
    // which is then reachable only bare (issue #776). `time` is the only one.
    static bool is_zero_arg_builtin(const std::string &name) { return name == "time"; }

    // Look up the symbol-table key for `name` when rewriting an expression.
    // Mirrors compute_registration_name() but only mangles reserved words
    // that were actually registered on this evaluator, so built-in tokens
    // (sin, if, time, ...) pass through unchanged.
    std::string remap_token(const std::string &name) const {
        std::string underscore_mapped = expr_compat::remap_name(name);
        if (underscore_mapped != name) {
            return underscore_mapped;
        }
        auto it = mangled_user_names.find(name);
        if (it != mangled_user_names.end()) {
            return it->second;
        }
        return name;
    }

    // Rewrite `name()` → `name` for any identifier registered as a scalar
    // variable on this evaluator. BNGL's grammar (per BNG2.pl's
    // bng2/Perl2/Expression.pm:870-927) accepts an Observable as a
    // zero-arg call (`obs()`), and BNG2.pl preserves that syntax verbatim
    // when emitting .net rate laws / parameter expressions / event
    // expressions. ExprTk's grammar would parse `obs()` as the implicit
    // multiplication `obs * ()` and reject the empty parens with ERR248.
    // We close the gap by stripping the trailing `()` for any name we
    // know is a scalar — leaving function names (built-ins like `sin`,
    // `time`, user-defined Func0/1/2/3) untouched, since those go
    // through add_function and are not in scalar_variable_names.
    //
    // A built-in can end up in scalar_variable_names after all: a model may
    // declare a scalar under a built-in's name, which define_variable registers
    // under the mangled key and records by its source name. BNG2.pl rejects a
    // *parameter* named `time` but accepts an *observable* named `time`, and a
    // hand-written .net can declare either. `time()` must still read the clock
    // then, so a zero-argument built-in call is never stripped (issue #776):
    // stripping it turned the clock into the model scalar, silently.
    std::string strip_empty_parens(const std::string &expr) const {
        if (scalar_variable_names.empty())
            return expr;
        std::string result;
        result.reserve(expr.size());
        size_t i = 0;
        while (i < expr.size()) {
            const bool at_boundary =
                (i == 0) ||
                (!std::isalnum(static_cast<unsigned char>(expr[i - 1])) && expr[i - 1] != '_');
            const bool ident_start =
                (std::isalpha(static_cast<unsigned char>(expr[i])) || expr[i] == '_');
            if (at_boundary && ident_start) {
                size_t start = i;
                i++;
                while (i < expr.size() &&
                       (std::isalnum(static_cast<unsigned char>(expr[i])) || expr[i] == '_')) {
                    i++;
                }
                std::string ident = expr.substr(start, i - start);
                if (i + 1 < expr.size() && expr[i] == '(' && expr[i + 1] == ')' &&
                    scalar_variable_names.count(ident) && !is_zero_arg_builtin(ident)) {
                    if (expr_compat::starts_a_word_at(expr, i + 2)) {
                        throw std::runtime_error(
                            expr_compat::written_against_empty_call_error(expr, ident));
                    }
                    result += ident;
                    i += 2;
                } else {
                    result += ident;
                }
                continue;
            }
            result += expr[i];
            i++;
        }
        return result;
    }

    // Rewrite all identifier tokens in `expr` through remap_token().
    std::string remap_expression(const std::string &expr) const {
        std::string result;
        result.reserve(expr.size() + 16);
        size_t i = 0;
        while (i < expr.size()) {
            const bool at_boundary =
                (i == 0) ||
                (!std::isalnum(static_cast<unsigned char>(expr[i - 1])) && expr[i - 1] != '_');
            const bool ident_start =
                (std::isalpha(static_cast<unsigned char>(expr[i])) || expr[i] == '_');
            if (at_boundary && ident_start) {
                size_t start = i;
                i++;
                while (i < expr.size() &&
                       (std::isalnum(static_cast<unsigned char>(expr[i])) || expr[i] == '_')) {
                    i++;
                }
                const std::string token = expr.substr(start, i - start);
                // A declared symbol that collides with an ExprTk reserved name
                // and is *also* used in call form (`frac(x)`) is genuinely
                // ambiguous in a single flat namespace — raise the same clear,
                // deterministic error the NFsim mu::Parser shim does, rather
                // than rewriting to r_<name> and letting ExprTk emit a cryptic
                // "not a function" message. strip_empty_parens() has already
                // removed legitimate zero-arg scalar calls (`obs()`), so any
                // `name(` left for a mangled symbol is a real call form. Only
                // reserved-mangled names are tracked in mangled_user_names;
                // underscore remaps are not, so they fall through untouched.
                if (mangled_user_names.count(token)) {
                    size_t j = i;
                    while (j < expr.size() && std::isspace(static_cast<unsigned char>(expr[j]))) {
                        j++;
                    }
                    if (j < expr.size() && expr[j] == '(' && is_zero_arg_builtin(token)) {
                        // `time()` with a model scalar also named `time`: the
                        // call form is the built-in clock, the bare name is the
                        // scalar (r_time). Not ambiguous — BNG gives `time()`
                        // no other meaning — so emit the built-in unmapped
                        // rather than raise (issue #776).
                        result += token;
                        continue;
                    }
                    if (j < expr.size() && expr[j] == '(') {
                        throw std::runtime_error(
                            "identifier '" + token +
                            "' is both a declared model "
                            "symbol and used as a function call '" +
                            token +
                            "(...)'; "
                            "ExprTk reserves '" +
                            token +
                            "' as a built-in and a single "
                            "flat namespace cannot hold both meanings — rename the "
                            "model symbol");
                    }
                }
                result += remap_token(token);
                continue;
            }
            result += expr[i];
            i++;
        }
        return result;
    }

    void add_remapped_constant(const std::string &name, double value) {
        std::string mapped = expr_compat::compute_registration_name(name);
        if (mapped != name && name[0] != '_') {
            mangled_user_names[name] = mapped;
        }
        symbol_table.add_constant(mapped, value);
        constant_symbol_names.insert(mapped);
        scalar_variable_names.insert(name);
        ahead.clear();
    }

    void init_builtins() {
        // Register built-in constants
        // Note: ExprTk rejects '_' prefix, so we remap to "u_" internally
        add_remapped_constant("_pi", 3.14159265358979323846);
        add_remapped_constant("_e", 2.71828182845904523536);
        add_remapped_constant("_NA", 6.02214076e23);
        add_remapped_constant("_kB", 1.380649e-23);
        add_remapped_constant("_R", 8.314462618153241);
        add_remapped_constant("_h", 6.62607015e-34);
        add_remapped_constant("_F", 96485.33212331002);

        // Wire the non-finite-return diagnostic into every owned adapter.
        // time_func is intentionally omitted (see TimeFunction comment), and
        // round_func needs none: std::round of a finite value is finite.
        mratio_func.warner = &nonfinite_warner;
        ln_func.warner = &nonfinite_warner;
        rint_func.warner = &nonfinite_warner;
        sign_func.warner = &nonfinite_warner;
        tgamma_func.warner = &nonfinite_warner;

        // Register backward-compatible aliases
        symbol_table.add_function("ln", ln_func);
        symbol_table.add_function("rint", rint_func);
        // A reserved name: ExprTk's builtin is disabled in configure_parser().
        symbol_table.add_reserved_function("round", round_func);
        symbol_table.add_function("sign", sign_func);
        symbol_table.add_function("tgamma", tgamma_func);

        // Register built-in functions
        // Note: ExprTk has a built-in `if` keyword (grammar-level) that handles
        // if(cond, true_val, false_val) natively. No custom function needed.
        symbol_table.add_function("mratio", mratio_func);

        // time() — pointer set later via set_time_ptr().
        // We do NOT register `t` here so that `t` is free for use as a model
        // identifier (matches BNG2.pl convention).
        symbol_table.add_function("time", time_func);
    }

    // The distrib draws (issue #2351), registered on first use.
    SymbolTable &draws() {
        if (!draw_table) {
            auto table = std::make_unique<SymbolTable>();
            for (const DistribSpec &spec : kDistribSpecs) {
                draw_funcs.push_back(std::make_unique<DistribFunction<double>>(spec, &event_rng));
                if (!table->add_function(spec.name, *draw_funcs.back())) {
                    throw std::logic_error(std::string("ExprTk refused the draw ") + spec.name);
                }
            }
            draw_table = std::move(table);
        }
        return *draw_table;
    }

    // Issue #2351: a model symbol (a parameter, species, observable or
    // function) named like a draw is the model's own, read with a bracket.
    std::function<bool(const std::string &)> own_symbol() const {
        return [this](const std::string &name) { return symbol_table.symbol_exists(name, false); };
    }

    static bool is_draw(const std::string &name) {
        for (const DistribSpec &spec : kDistribSpecs) {
            if (name == spec.name) {
                return true;
            }
        }
        return false;
    }

    Impl() { init_builtins(); }

    // Whether `name` is a function this evaluator can call: a built-in, a
    // model's, or a draw.
    bool has_function(const std::string &name) const {
        return symbol_table.get_function(name) != nullptr || is_draw(name);
    }

    // Build the parser on demand. An evaluator that never compiles anything —
    // every discarded default-constructed one on the clone path, and every
    // expression-free model — never pays for it.
    Parser &acquire_parser() {
        if (!parser) {
            parser = std::make_unique<Parser>();
            configure_parser(*parser);
        }
        return *parser;
    }

    // Every parser this evaluator uses is configured here, so the one that
    // compiles an expression and the one that later re-reads it to collect its
    // variables (referenced_variable_addresses) accept exactly the same inputs.
    // They did not: the collector was ExprTk's own collect_variables(), which
    // builds a default parser, and an expression deeper than that parser's
    // limit compiled here and came back as reading no variables (issue #779).
    static constexpr std::size_t kMaxStackDepth = 4096;
    static void configure_parser(Parser &p) {
        // Increase max stack depth for deeply nested if() expressions.
        // ExprTk default is 400 (~200 nested if()), muParser handled 2000.
        p.settings().set_max_stack_depth(kMaxStackDepth);
        // `round` resolves to RoundFunction in the symbol table (issue #684).
        p.settings().disable_base_function(Parser::settings_t::e_bf_round);
        // No loops, switch or return: not BNG, and a loop is where ExprTk
        // 1e4a80b frees a node twice (issue #1489).
        expr_compat::disable_non_bngl_control_structures(p);
        // Each operation of the text, in the text's order, as the generated C.
        expr_compat::compute_as_written(p);
    }

    void set_time_ptr(double *ptr) { time_func.time_ptr = ptr; }

    int compile_text(const std::string &text, bool allow_draws, const std::string *written);

    // The names the printer reads, as this evaluator holds them now: a text
    // compiled before a name is registered reads it as no scalar, as it did
    // when the engine read the text itself.
    struct Names final : ExpressionNames {
        const Impl &impl;
        explicit Names(const Impl &i) : impl(i) {}
        bool is_scalar(const std::string &name) const override {
            return impl.scalar_variable_names.count(name) != 0;
        }
        std::string key(const std::string &name) const override { return impl.remap_token(name); }
        bool is_function(const std::string &name) const override { return impl.has_function(name); }
    };
};

ExprTkEvaluator::ExprTkEvaluator() : impl_(std::make_unique<Impl>()) {}

ExprTkEvaluator::~ExprTkEvaluator() = default;

bool ExprTkEvaluator::try_define_variable(const std::string &name, double *addr) {
    std::string mapped = expr_compat::compute_registration_name(name);
    if (!impl_->symbol_table.add_variable(mapped, *addr))
        return false;
    if (mapped != name && (name.empty() || name[0] != '_')) {
        impl_->mangled_user_names[name] = mapped;
    }
    impl_->scalar_variable_names.insert(name);
    impl_->ahead.clear();
    return true;
}

void ExprTkEvaluator::define_variable(const std::string &name, double *addr) {
    if (!try_define_variable(name, addr)) {
        const std::string mapped = expr_compat::compute_registration_name(name);
        const bool reserved = expr_compat::is_exprtk_reserved(name);
        std::string detail;
        if (reserved) {
            // The mangled form already exists — most often because another
            // BNG name collides with the mangled key (e.g., user has both
            // `const` and a separate `r_const`).
            detail = "name '" + name + "' is an ExprTk reserved word; bngsim mangles it to '" +
                     mapped +
                     "', and that mangled key is already registered. Rename one of the "
                     "conflicting parameters.";
        } else if (impl_->symbol_table.symbol_exists(mapped)) {
            detail = "name '" + name + "' (mapped: '" + mapped +
                     "') is already registered. Check the .net file for duplicate "
                     "parameter / observable / species names (case-sensitive).";
        } else {
            // add_variable gives the same `false` for a name that is no ExprTk
            // symbol as for a duplicate, and a name like `k-1` or `2k` was told
            // to look for a duplicate that is not there. Nothing holds the name,
            // so the name itself was refused.
            detail = "name '" + name + "' (mapped: '" + mapped +
                     "') is not a valid identifier: one starts with a letter or an "
                     "underscore and holds only letters, digits, underscores and "
                     "periods (not as its last character). Rename it.";
        }
        throw std::runtime_error("ExprTk: failed to register variable '" + name + "'. " + detail);
    }
}

void ExprTkEvaluator::define_constant(const std::string &name, double value) {
    impl_->add_remapped_constant(name, value);
}

// symbol_table.add_function() refuses a name that is already registered, or
// that is not a valid ExprTk symbol, and the expression that later reads the
// name binds whatever is there. define_variable throws on the same refusal; a
// function has to as well, or a second table under one name (issue #772) is
// dropped while the model goes on as if it had been registered.
static void throw_function_not_registered(const std::string &name) {
    throw std::runtime_error("ExprTk: failed to register function '" + name +
                             "': the name is already registered or is not a valid "
                             "identifier.");
}

void ExprTkEvaluator::define_function(const std::string &name, Func0 fn) {
    auto adapter = std::make_unique<StdFunc0Adapter<double>>(std::move(fn));
    adapter->warner = &impl_->nonfinite_warner;
    adapter->fname = name;
    if (!impl_->symbol_table.add_function(name, *adapter))
        throw_function_not_registered(name);
    impl_->user_functions.push_back(std::move(adapter));
    impl_->ahead.clear();
}

void ExprTkEvaluator::define_function(const std::string &name, Func1 fn) {
    auto adapter = std::make_unique<StdFunc1Adapter<double>>(std::move(fn));
    adapter->warner = &impl_->nonfinite_warner;
    adapter->fname = name;
    if (!impl_->symbol_table.add_function(name, *adapter))
        throw_function_not_registered(name);
    impl_->user_functions.push_back(std::move(adapter));
    impl_->ahead.clear();
}

void ExprTkEvaluator::define_function(const std::string &name, Func2 fn) {
    auto adapter = std::make_unique<StdFunc2Adapter<double>>(std::move(fn));
    adapter->warner = &impl_->nonfinite_warner;
    adapter->fname = name;
    if (!impl_->symbol_table.add_function(name, *adapter))
        throw_function_not_registered(name);
    impl_->user_functions.push_back(std::move(adapter));
    impl_->ahead.clear();
}

void ExprTkEvaluator::define_function(const std::string &name, Func3 fn) {
    auto adapter = std::make_unique<StdFunc3Adapter<double>>(std::move(fn));
    adapter->warner = &impl_->nonfinite_warner;
    adapter->fname = name;
    if (!impl_->symbol_table.add_function(name, *adapter))
        throw_function_not_registered(name);
    impl_->user_functions.push_back(std::move(adapter));
    impl_->ahead.clear();
}

// ─── C-style logical operator replacement ────────────────────────────────────
// BNG2.pl emits C-style && and || in if() conditions, but ExprTk uses
// 'and' and 'or' keywords. Replaced in compile(), after the identifier remap
// (issue #770: see the note there).
static std::string replace_logical_operators(const std::string &expr) {
    std::string result;
    result.reserve(expr.size() + 16);
    for (size_t i = 0; i < expr.size(); ++i) {
        if (i + 1 < expr.size()) {
            if (expr[i] == '&' && expr[i + 1] == '&') {
                result += " and ";
                i++; // skip second '&'
                continue;
            }
            if (expr[i] == '|' && expr[i + 1] == '|') {
                result += " or ";
                i++; // skip second '|'
                continue;
            }
        }
        result += expr[i];
    }
    return result;
}

// ─── The printer (issue #1921) ───────────────────────────────────────────────

namespace {

ExpressionPrinter &installed_printer() {
    static ExpressionPrinter printer;
    return printer;
}

// The prints compile() has had, each with the answers about names it rests
// on: an evaluator whose names give the same answers compiles the same print.
// A few prints a text, for names that answer otherwise. Bounded: past the
// budget it starts again empty. Never destroyed, so no compile at exit finds
// it gone; locked around a fork, so a child does not inherit it locked.
struct PrintCache {
    std::mutex mutex;
    std::unordered_map<std::string, std::vector<ExpressionPrint>> prints;
    std::size_t bytes = 0;
};
constexpr std::size_t kPrintCacheBytes = std::size_t{64} << 20;
constexpr std::size_t kPrintsPerText = 4;

PrintCache &print_cache();

#ifndef _WIN32
void lock_print_cache() { print_cache().mutex.lock(); }
void unlock_print_cache() { print_cache().mutex.unlock(); }
#endif

PrintCache &print_cache() {
    static PrintCache *cache = [] {
        auto *c = new PrintCache;
#ifndef _WIN32
        pthread_atfork(lock_print_cache, unlock_print_cache, unlock_print_cache);
#endif
        return c;
    }();
    return *cache;
}

std::size_t print_bytes(const std::string &text, const ExpressionPrint &p) {
    std::size_t n = text.size() + p.text.size() + 64;
    for (const auto &a : p.answers) {
        n += a.name.size() + a.answer.size() + 48;
    }
    return n;
}

// Whether `names` gives every answer `print` rests on.
bool answers_alike(const ExpressionNames &names, const ExpressionPrint &print) {
    for (const auto &a : print.answers) {
        switch (a.what) {
        case 's':
            if (names.is_scalar(a.name) != (a.answer == "1"))
                return false;
            break;
        case 'k':
            if (names.key(a.name) != a.answer)
                return false;
            break;
        default:
            if (names.is_function(a.name) != (a.answer == "1"))
                return false;
        }
    }
    return true;
}

} // namespace

void set_expression_printer(ExpressionPrinter printer) { installed_printer() = std::move(printer); }

bool has_expression_printer() { return static_cast<bool>(installed_printer()); }

// The printer's text for `expr` in `names`: a kept print whose answers
// `names` gives, else the printer's, kept. Nothing where the printer cannot
// print now. A refusal propagates.
static std::optional<std::string> print_text(const ExpressionPrinter &printer,
                                             const std::string &expr,
                                             const ExpressionNames &names) {
    PrintCache &cache = print_cache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.prints.find(expr);
        if (it != cache.prints.end()) {
            for (const auto &p : it->second) {
                if (answers_alike(names, p)) {
                    return p.text;
                }
            }
        }
    }
    // No lock is held while the printer runs: it takes Python's.
    ExpressionPrint print;
    try {
        print = printer(expr, names);
    } catch (const ExpressionPrinterUnavailable &) {
        return std::nullopt;
    }
    std::string printed = print.text;
    const std::size_t size = print_bytes(expr, print);
    if (size <= kPrintCacheBytes / 64) {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.bytes + size > kPrintCacheBytes) {
            cache.prints.clear();
            cache.bytes = 0;
        }
        auto &kept = cache.prints[expr];
        if (kept.size() >= kPrintsPerText) {
            cache.bytes -= print_bytes(expr, kept.front());
            kept.erase(kept.begin());
        }
        kept.push_back(std::move(print));
        cache.bytes += size;
    }
    return printed;
}

void ExprTkEvaluator::print_ahead(const std::vector<const std::string *> &texts) {
    const ExpressionPrinter &printer = installed_printer();
    if (!printer) {
        return;
    }
    const Impl::Names names{*impl_};
    for (const std::string *text : texts) {
        try {
            if (std::optional<std::string> printed = print_text(printer, *text, names)) {
                impl_->ahead.emplace(*text, std::move(*printed));
            }
        } catch (const std::exception &) {
            // compile() meets the refusal again, at the same text, and
            // reports it; nothing after it is compiled.
            break;
        }
    }
}

void ExprTkEvaluator::forget_ahead() { impl_->ahead.clear(); }

// A draw where only an event assignment may make one (issue #2351).
static std::string draw_refusal(const char *name, const std::string &expr) {
    return std::string("'") + name +
           "' draws a random number, and only an event assignment may call it: an "
           "expression anywhere else (a rate law, a function, an initial value, a rule, or "
           "an event's trigger, delay or priority) is evaluated as often as the solver "
           "needs, so it has no one value to draw. It is called in '" +
           expr + "'.";
}

int ExprTkEvaluator::compile(const std::string &expr) {
    // Issue #2351. Named here; without it the draw still would not compile,
    // because compile_preprocessed() registers the draws' table only for an
    // event assignment.
    if (!impl_->draws_allowed) {
        if (const char *drawn = drawn_function_in(expr, impl_->own_symbol())) {
            throw std::runtime_error(draw_refusal(drawn, expr));
        }
    }

    // The printer's text, compiled as it is: the tree has read the names, the
    // brackets of a scalar written as a call, `&&` and `||`, and the literals,
    // and printed them as ExprTk reads them.
    if (const ExpressionPrinter &printer = installed_printer()) {
        auto ahead = impl_->ahead.find(expr);
        if (ahead != impl_->ahead.end()) {
            return compile_preprocessed(ahead->second);
        }
        if (std::optional<std::string> printed = print_text(printer, expr, Impl::Names{*impl_})) {
            return compile_preprocessed(*printed);
        }
    }

    // No printer: a program without Python. The engine's own reading follows.
    // Strip `obs()` → `obs` for any name registered as a scalar variable.
    // BNGL accepts Observable references as zero-arg calls; ExprTk does
    // not. Run before remap_expression so we match against BNG-source
    // names, not their post-mangling forms.
    std::string stripped = impl_->strip_empty_parens(expr);

    // Remap identifiers before ExprTk compilation:
    //   - Unconditional: "_X" → "u_X" (ExprTk rejects '_' prefix)
    //   - Conditional:   reserved-word names registered on this evaluator
    //                    (e.g., user's `const` → `r_const`)
    std::string remapped = impl_->remap_expression(stripped);

    // Replace C-style logical operators LAST, after the identifier remap
    // (issue #770). The replacement inserts the ExprTk
    // keywords `and` / `or`, which are identifiers as far as the remap is
    // concerned: run first, a model symbol named `or` or `and` (mangled to
    // `r_or` / `r_and` at registration) captured the operator just inserted,
    // so `(x>2) || on` compiled as the implicit product `(x>2) r_or on` and
    // `(a)||(b)` tripped the "declared symbol used as a function call" guard.
    // `&&` and `||` contain no identifier characters, so the remap passes them
    // through untouched and the keywords inserted here are never rewritten.
    // Every expression without such a symbol compiles to exactly the text it
    // did before.
    std::string preprocessed = replace_logical_operators(remapped);

    // Then respell any literal ExprTk would read off by an ulp, so the
    // interpreter computes with the same numbers codegen does.
    preprocessed = expr_compat::exact_literals(preprocessed);

    // Issue #1415: refused, where ExprTk would keep only the bracket after it.
    // Read from the text as written, so the refusal quotes it: no rewrite above
    // turns a call into anything else or anything else into a call, and none
    // puts a bracket after a call (exact_literals writes the `*` before one).
    const std::string call = expr_compat::call_before_bracket(
        expr, [this](const std::string &name) { return impl_->has_function(name); });
    if (!call.empty()) {
        throw std::runtime_error(expr_compat::bracket_after_call_error(expr, call));
    }

    // Kept as compile_preprocessed() keeps a text (which also caches the
    // string), and refused there where it is a statement of ExprTk's own or
    // more than one statement.
    return impl_->compile_text(preprocessed, false, &expr);
}

int ExprTkEvaluator::compile_event_assignment(const std::string &expr) {
    struct Allow {
        bool &flag;
        explicit Allow(bool &f) : flag(f) { flag = true; }
        ~Allow() { flag = false; }
        Allow(const Allow &) = delete;
        Allow &operator=(const Allow &) = delete;
    } allow{impl_->draws_allowed};
    return compile(expr);
}

bool ExprTkEvaluator::draws(int expr_id) const {
    return impl_->drawing_expressions.count(expr_id) != 0;
}

void ExprTkEvaluator::set_event_rng(std::mt19937_64 *rng) { impl_->event_rng = rng; }

int ExprTkEvaluator::compile_preprocessed(const std::string &preprocessed_expr, bool allow_draws) {
    return impl_->compile_text(preprocessed_expr, allow_draws, nullptr);
}

// Compiles `text` and keeps it under the next id. With `written`, the
// expression as its author wrote it, `text` is one the Python printer has not
// read, and is refused where ExprTk compiles it and BNGL has no form for it:
// a statement of ExprTk's own (expr_compat::statement_form), or more than one
// statement, of which ExprTk keeps the last one's value. What ExprTk itself
// refuses, it reports first, as it did.
//
// ExprTk refuses a second statement inside brackets: text after a complete
// expression that no operator joins to it, such as `(1)(2) true` or
// `1 if(c, 2, 3)`, which read `true` and the if() alone. So the text is
// compiled in brackets, and that expression kept: one compile for a text that
// is one expression, as before. The closing bracket goes on a new line, out of
// the reach of a comment at the end of the text. Only when that does not
// compile is the text compiled as written, to tell what ExprTk refuses from a
// second statement, and from a text nested to the parser's depth limit, which
// the bracket alone took past it and which is read once more with room for it. A text that closes a
// bracket it did not open is compiled as written first: `1) + (2` in brackets is another
// expression.
int ExprTkEvaluator::Impl::compile_text(const std::string &text, bool allow_draws,
                                        const std::string *written) {
    // The draws' table only for an event assignment that calls one: anywhere
    // else a draw is then an undefined symbol, so a call the refusal in
    // compile() did not see still cannot compile.
    const bool calls_draw =
        (allow_draws || draws_allowed) && drawn_function_in(text, own_symbol()) != nullptr;
    const auto fresh = [&]() {
        Expression e;
        e.register_symbol_table(symbol_table);
        if (calls_draw) {
            e.register_symbol_table(draws());
        }
        return e;
    };
    Expression expression = fresh();

    // No lock: the parser belongs to this evaluator alone (issue #257), so the
    // error() read below can only be reporting this compile()'s own failure.
    // With the parser shared, the two had to be one critical section, because
    // error() reads state the next compile() on that parser overwrites (#201).
    Parser &parser = acquire_parser();
    const auto as_written = [&]() {
        expression = fresh();
        if (!parser.compile(text, expression)) {
            throw std::runtime_error("ExprTk compilation failed for expression: '" + text + "' — " +
                                     parser.error());
        }
    };
    if (written == nullptr) {
        as_written();
    } else {
        const StatementReading reading = read_statements(text);
        const std::string in_brackets = "(" + text + "\n)";
        // What ExprTk says refusing the text in brackets; empty where it compiles.
        std::string refused;
        if (!reading.closes_only_its_own) {
            // ExprTk refuses such a text, and this throws; were it ever to
            // compile, it is still read in brackets below.
            as_written();
            Expression whole = fresh();
            if (!parser.compile(in_brackets, whole)) {
                refused = parser.error();
            }
        } else if (!parser.compile(in_brackets, expression)) {
            refused = parser.error();
            as_written();
        }
        if (!reading.form.empty()) {
            throw std::runtime_error(expr_compat::statement_form_error(*written, reading.form));
        }
        if (refused.find("stack depth") != std::string::npos) {
            // The text compiles as written, and in brackets ran out of depth:
            // it is nested to the limit, and the bracket took it past. Whether
            // a second statement follows is not yet read (the depth ran out
            // before it), so the brackets are read again with room for them.
            parser.settings().set_max_stack_depth(kMaxStackDepth + 2);
            Expression whole = fresh();
            refused = parser.compile(in_brackets, whole) ? std::string() : parser.error();
            parser.settings().set_max_stack_depth(kMaxStackDepth);
        }
        if (!refused.empty()) {
            throw std::runtime_error(
                "Expression '" + *written +
                "' is more than one statement to ExprTk: some part of it follows a complete "
                "expression with no operator between them. ExprTk would keep only the last "
                "statement's value; BioNetGen rejects it as a syntax error. Write the "
                "missing operator.");
        }
    }

    const int id = static_cast<int>(expressions.size());
    expressions.push_back(std::move(expression));
    preprocessed_strings.push_back(text);
    if (calls_draw) {
        drawing_expressions.insert(id);
    }
    return id;
}

// ─── Repeated subexpressions, computed once (issue #1669) ───────────────────
//
// A state switch's residual is its condition with every function it reads
// written in, so a rule read four times is written four times, and one that
// reads another is written in each copy. BIOMD0000000385's ten residuals came
// to 64,746 nodes, of 183 different subexpressions, and reading them was three
// quarters of every run: CVODE reads every residual at every step and at every
// output row.
//
// Each parenthesised group and each call that occurs more than once is computed
// once, into a local variable, in the order its readers need: `var c0 := (a*b);
// var c1 := sqrt((c0)+1); (c1)*(c1)`. Only for plain arithmetic: a conditional
// (if, and, or, a ternary) computes one branch, and computed ahead of it, a
// group in the other could warn of a value nothing reads. Anything else this
// does not read as such, and a text with nothing to share, compiles as it is.
namespace {

class GroupSharer {
  public:
    explicit GroupSharer(const std::string &text) : text_(text) {}

    // The program, or "" where the text compiles as it is. `taken` says
    // whether a name is the model's. `literal(text, value)` says whether
    // ExprTk folds `text` to a constant when it compiles it, and to what,
    // where `text` reads each repeated group in it as a name that `hold(name,
    // constant, value)` has declared first: a constant of that value, or a
    // variable.
    template <class Taken, class Hold, class Literal>
    std::string program(const Taken &taken, const Hold &hold, const Literal &literal) {
        if (!plain()) {
            return {};
        }
        size_t i = 0;
        std::string root;
        if (!parse(i, root, /*depth=*/0) || i != text_.size()) {
            return {};
        }
        prefix_ = "bngsim_cse";
        while (prefix_taken(taken)) {
            prefix_ += "x";
        }
        // A group ExprTk folds to a constant, `(-3)`, `sqrt(9)` or `(1-1)*y`,
        // stays as it is written: as a variable it would be no constant to
        // ExprTk, which then computes what reads it another way. `A^(-3)` is
        // 1/(A*A*A) to ExprTk, and A^c for a variable c is std::pow, which
        // parts from that in the last bit, so the residual and the condition
        // it stands for could take opposite sides of the switch (lanl/bngsim
        // #1802). ExprTk is asked of each repeated group, inner ones first
        // (a group's id is given as it closes), with each repeated group in it
        // read as it will be: a variable if it is shared, the constant it
        // folds to if not. So each group is compiled once, at the length of
        // its own text.
        //
        // What reads a shared group computes the same operations on it as on
        // the group written out (exprtk_as_written.hpp), but for one thing:
        // whether ExprTk drops a constant 0 beside it. `0*c` for a variable c
        // is the constant 0, and `0*(y+1)` is computed, so `A^(0*(y+1)+3)` is
        // std::pow, and A*A*A with (y+1) in a variable. So a group with such a
        // 0 for an operand is written out in full, and so is every group in
        // it, wherever else they are shared. Not for a 0 that is added, where
        // the group's value is used in no way that tells -0 from 0: that is
        // all adding it changes.
        folds_.assign(bodies_.size(), 0);
        zero_.assign(bodies_.size(), 0);
        in_full_.assign(bodies_.size(), 0);
        std::vector<char> constant(bodies_.size(), 0); // no name in it, by id
        const std::vector<char> signs = reads_sign_of_zero(root);
        const auto in_full = [&](const std::string &body, bool sign) {
            const int zeros = ZeroOperands<Literal>{*this, body, literal}.find();
            return (zeros & kZeroFactor) != 0 || (sign && (zeros & kZeroAdded) != 0);
        };
        bool any = false;
        for (size_t id = 0; id < bodies_.size(); ++id) {
            const std::string &body = bodies_[id];
            in_full_[id] = in_full(body, signs[id] != 0) ? 1 : 0;
            constant[id] = reads_no_name(body, constant) ? 1 : 0;
            // Any other group reads a name and has nothing to fold it by:
            // `(-(0*z))` folds by the group in it, and `pow(z,0)` by the 0.
            const bool may_fold = constant[id] != 0 || in_full_[id] != 0 || reads_a_constant(body);
            if (!repeated(id) && !may_fold) {
                continue;
            }
            double value = 0.0;
            if (literal(held(body, in_full_[id] != 0), value)) {
                folds_[id] = 1;
                zero_[id] = value == 0.0 ? 1 : 0;
            }
            if (repeated(id)) {
                any = any || folds_[id] == 0;
                hold(prefix_ + std::to_string(id), folds_[id] != 0, value);
            }
        }
        if (!any || in_full(root, /*sign=*/false)) {
            return {};
        }
        defined_.assign(bodies_.size(), 0);
        std::string out;
        const std::string tail = expand(root, out, /*in_full=*/false);
        if (out.empty()) {
            return {}; // each repeat is in a group written out in full
        }
        out += tail;
        return out;
    }

  private:
    const std::string &text_;
    std::vector<std::string> bodies_; // each group or call as written, by id
    std::vector<int> count_;          // occurrences, by id
    std::unordered_map<std::string, size_t> ids_;
    std::vector<std::string> names_; // identifiers in the text
    std::vector<char> folds_;        // ExprTk folds the group to a constant, by id
    std::vector<char> zero_;         // and the constant is 0, by id
    std::vector<char> in_full_;      // written out with every group in it, by id
    std::vector<char> defined_;
    std::string prefix_;

    static constexpr char kOpen = '\x01';
    static constexpr char kClose = '\x02';

    static bool ident_start(char c) {
        return std::isalpha(static_cast<unsigned char>(c)) != 0 || c == '_';
    }
    static bool ident_char(char c) {
        return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_' || c == '.';
    }

    // Plain arithmetic: no character a statement, string, vector or logical
    // operator is spelled with, and no keyword.
    bool plain() {
        for (char c : text_) {
            if (c == kOpen || c == kClose || std::strchr("?;:[]{}\"'~$&|!#@\\", c) != nullptr) {
                return false;
            }
        }
        static const std::unordered_set<std::string> keywords = {
            "if",    "else",  "while",    "for",    "switch", "case", "default", "repeat",
            "until", "break", "continue", "return", "var",    "and",  "or",      "nand",
            "nor",   "xor",   "xnor",     "not",    "mand",   "mor",  "in",      "like",
            "ilike", "true",  "false",    "null",   "swap",   "const"};
        for (size_t i = 0; i < text_.size();) {
            const char c = text_[i];
            if (starts_number(text_, i)) {
                i = skip_number_at(text_, i);
                continue;
            }
            if (ident_start(c)) {
                size_t j = i;
                while (j < text_.size() && ident_char(text_[j])) {
                    ++j;
                }
                std::string word = text_.substr(i, j - i);
                if (keywords.count(word) != 0) {
                    return false;
                }
                names_.push_back(std::move(word));
                i = j;
                continue;
            }
            ++i;
        }
        return true;
    }

    // Whether a number starts at i in `s`, where no name or number does before.
    static bool starts_number(const std::string &s, size_t i) {
        const auto digit = [&](size_t k) {
            return k < s.size() && std::isdigit(static_cast<unsigned char>(s[k])) != 0;
        };
        return digit(i) || (s[i] == '.' && digit(i + 1));
    }

    static size_t skip_number_at(const std::string &s, size_t i) {
        const auto digit = [&](size_t k) {
            return k < s.size() && std::isdigit(static_cast<unsigned char>(s[k])) != 0;
        };
        while (i < s.size() && (digit(i) || s[i] == '.')) {
            ++i;
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            size_t j = i + 1;
            if (j < s.size() && (s[j] == '+' || s[j] == '-')) {
                ++j;
            }
            if (digit(j)) {
                i = j;
                while (digit(i)) {
                    ++i;
                }
            }
        }
        return i;
    }

    template <class Taken> bool prefix_taken(const Taken &taken) const {
        for (const std::string &n : names_) {
            if (n.compare(0, prefix_.size(), prefix_) == 0) {
                return true;
            }
        }
        for (size_t k = 0; k < bodies_.size(); ++k) {
            if (taken(prefix_ + std::to_string(k))) {
                return true;
            }
        }
        return false;
    }

    static constexpr int kZeroAdded = 1;  // a constant 0 added to something
    static constexpr int kZeroFactor = 2; // one beside a * / % or ^

    // Finds the constant 0s in a body, outside its groups, that ExprTk may
    // drop: reads its operators as ExprTk does, and asks of each run of
    // constants beside an operand that is none, `0`, `(1-1)` or the `6%3` of
    // `6%3*g`, whether it is 0. A 0 taken away, or taken from, is none:
    // ExprTk computes `g-0` and `0-g` whatever g is, and a condition `g > 0`
    // has the residual `(g)-(0)`.
    template <class Literal> struct ZeroOperands {
        const GroupSharer &sharer;
        const std::string &body;
        const Literal &literal;
        size_t at = 0;
        int found = 0;

        struct Operand {
            size_t begin = 0;
            size_t end = 0;
            bool constant = false;
        };

        int find() {
            while (at < body.size()) {
                const size_t from = at;
                sum();
                if (at == from) {
                    ++at; // a bracket, a comma or a comparison
                }
            }
            return found;
        }

      private:
        char peek() {
            while (at < body.size() && std::isspace(static_cast<unsigned char>(body[at])) != 0) {
                ++at;
            }
            return at < body.size() ? body[at] : '\0';
        }

        bool zero(const Operand &x) const {
            const std::string text = body.substr(x.begin, x.end - x.begin);
            if (text.front() == kOpen && text.find(kClose) == text.size() - 1) {
                return sharer.zero_[std::stoul(text.substr(1))] != 0;
            }
            // Most are a plain number, and it is enough to see that it is not 0.
            if (text.size() < 300 && text.find_first_not_of("0123456789.") == std::string::npos &&
                text.find_first_of("123456789") != std::string::npos) {
                return false;
            }
            double value = 1.0;
            return literal(sharer.held(text, true), value) && value == 0.0;
        }

        Operand join(const Operand &left, char op, const Operand &right) {
            if (left.constant != right.constant && op != '-' &&
                zero(left.constant ? left : right)) {
                found |= op == '+' ? kZeroAdded : kZeroFactor;
            }
            return {left.begin, right.end, left.constant && right.constant};
        }

        Operand sum() {
            Operand left = product();
            for (char op = peek(); op == '+' || op == '-'; op = peek()) {
                ++at;
                left = join(left, op, product());
            }
            return left;
        }

        Operand product() {
            Operand left = power();
            for (char op = peek(); op == '*' || op == '/' || op == '%'; op = peek()) {
                ++at;
                left = join(left, op, power());
            }
            return left;
        }

        // -2^2 is -(2^2), and 2^3^2 is 2^(3^2).
        Operand power() {
            const char sign = peek();
            const size_t begin = at;
            if (sign == '-' || sign == '+') {
                ++at;
                Operand x = power();
                x.begin = begin;
                return x;
            }
            const Operand base = operand();
            if (peek() != '^') {
                return base;
            }
            ++at;
            return join(base, '^', power());
        }

        Operand operand() {
            const char c = peek();
            Operand x{at, at, false};
            if (c == kOpen) {
                const size_t close = body.find(kClose, at);
                x.constant = sharer.folds_[std::stoul(body.substr(at + 1, close - at - 1))] != 0;
                at = close + 1;
            } else if (ident_start(c)) {
                while (at < body.size() && ident_char(body[at])) {
                    ++at;
                }
                const size_t name_end = at;
                if (peek() == '(') {
                    ++at;
                    if (peek() == ')') {
                        x.end = ++at; // `time()`
                        return x;
                    }
                }
                at = name_end; // the call the body is: its bracket is no operand
            } else if (c != '\0' && starts_number(body, at)) {
                at = skip_number_at(body, at);
                x.constant = true;
            }
            x.end = at;
            return x;
        }
    };

    // Whether `body` is a sum with a number in it that is not 0: `1+g` is the
    // same for a g of -0 and of 0.
    static bool adds_a_number(const std::string &body) {
        if (body.find_first_of(",<>=") != std::string::npos) {
            return false;
        }
        for (size_t i = 0; i < body.size();) {
            if (ident_start(body[i])) {
                while (i < body.size() && ident_char(body[i])) {
                    ++i;
                }
                continue;
            }
            if (body[i] == kOpen) {
                i = body.find(kClose, i) + 1;
                continue;
            }
            if (!starts_number(body, i)) {
                ++i;
                continue;
            }
            const size_t end = skip_number_at(body, i);
            // A term of its own: nothing but a sum's signs on either side.
            const size_t after = body.find_first_not_of(" \t\r\n", end);
            const size_t sign =
                i == 0 ? std::string::npos : body.find_last_not_of(" \t\r\n", i - 1);
            const size_t before =
                i == 0 ? std::string::npos : body.find_last_not_of(" \t\r\n+-", i - 1);
            const bool first = before == std::string::npos || body[before] == '(';
            const bool added =
                first || (before != sign && std::strchr("*/%^", body[before]) == nullptr);
            const bool ends =
                after == std::string::npos || std::strchr("+-)", body[after]) != nullptr;
            const std::string number = body.substr(i, end - i);
            if (added && ends && number.find_first_of("eE") == std::string::npos &&
                number.size() < 300 && number.find_first_of("123456789") != std::string::npos) {
                return true;
            }
            i = end;
        }
        return false;
    }

    // By id, whether what the residual `root` makes of a group's value, or a
    // call of its arguments', may tell -0 from 0: it divides by it, raises it
    // or raises to it, or hands it to a function not known to take the two
    // alike. Anywhere else one in place of the other changes at most the sign
    // of another zero.
    std::vector<char> reads_sign_of_zero(const std::string &root) const {
        static const std::unordered_set<std::string> alike = {
            "abs",   "sqrt",  "exp",   "expm1", "log",  "log2", "log10", "log1p", "sin",
            "cos",   "tan",   "asin",  "acos",  "atan", "sinh", "cosh",  "tanh",  "asinh",
            "acosh", "atanh", "floor", "ceil",  "min",  "max",  "sum",   "avg"};
        std::vector<char> signs(bodies_.size(), 0);
        const auto read = [&](const std::string &body, bool sign) {
            for (size_t i = body.find(kOpen); i != std::string::npos; i = body.find(kOpen, i + 1)) {
                const size_t close = body.find(kClose, i);
                const size_t after = body.find_first_not_of(" \t\r\n", close + 1);
                const size_t before =
                    i == 0 ? std::string::npos : body.find_last_not_of(" \t\r\n+-", i - 1);
                if (sign || (after != std::string::npos && body[after] == '^') ||
                    (before != std::string::npos && std::strchr("/%^", body[before]) != nullptr)) {
                    signs[std::stoul(body.substr(i + 1, close - i - 1))] = 1;
                }
            }
        };
        read(root, false);
        // A group closes before the ones it is in, so those have the later ids.
        for (size_t id = bodies_.size(); id-- > 0;) {
            const std::string &body = bodies_[id];
            size_t name_end = 0;
            while (ident_char(body[name_end])) {
                ++name_end;
            }
            if (name_end > 0 && alike.count(body.substr(0, name_end)) == 0) {
                // Its arguments' signs are read, whatever is made of its value:
                // those of the groups in them, and that of `0+g` written there.
                signs[id] = 1;
                read(body, true);
            } else {
                read(body, signs[id] != 0 && !adds_a_number(body));
            }
        }
        return signs;
    }

    // Whether a group in `body` folds to a constant, or `body` is a call with
    // a number among its arguments.
    bool reads_a_constant(const std::string &body) const {
        const bool call = body.front() != '(';
        for (size_t i = 0; i < body.size();) {
            if (body[i] == kOpen) {
                const size_t close = body.find(kClose, i);
                if (folds_[std::stoul(body.substr(i + 1, close - i - 1))] != 0) {
                    return true;
                }
                i = close + 1;
            } else if (ident_start(body[i])) {
                while (i < body.size() && ident_char(body[i])) {
                    ++i;
                }
            } else if (call && starts_number(body, i)) {
                return true;
            } else {
                ++i;
            }
        }
        return false;
    }

    // Whether `body` reads no name but that of the function it calls, and no
    // group in it does (`constant` says which do not, for the groups before
    // it).
    static bool reads_no_name(const std::string &body, const std::vector<char> &constant) {
        size_t i = 0;
        while (body[i] != '(') {
            ++i; // the name of the call, if it is one
        }
        while (i < body.size()) {
            if (body[i] == kOpen) {
                const size_t close = body.find(kClose, i);
                if (constant[std::stoul(body.substr(i + 1, close - i - 1))] == 0) {
                    return false;
                }
                i = close + 1;
            } else if (starts_number(body, i)) {
                i = skip_number_at(body, i);
            } else if (ident_start(body[i])) {
                return false;
            } else {
                ++i;
            }
        }
        return true;
    }

    // Computed once: read more than once, more than a name or a number in
    // brackets, and no constant to ExprTk.
    bool shared(size_t id) const { return repeated(id) && folds_[id] == 0; }

    // Read more than once, and more than a name or a number in brackets.
    bool repeated(size_t id) const {
        if (count_[id] < 2) {
            return false;
        }
        const std::string &body = bodies_[id];
        for (size_t k = 1; k + 1 < body.size(); ++k) {
            if (!ident_char(body[k])) {
                return true;
            }
        }
        return body.front() != '(';
    }

    // Reads text_ from i up to the bracket that closes the one before i (or to
    // the end at depth 0), into `out`, with each group and each call as
    // kOpen id kClose. False on a bracket that does not match.
    bool parse(size_t &i, std::string &out, int depth) {
        size_t name_at = std::string::npos; // where `out` holds the name a bracket follows
        while (i < text_.size()) {
            const char c = text_[i];
            if (std::isspace(static_cast<unsigned char>(c)) != 0) {
                out += c; // kept: it may part two names, or a name and a number
                ++i;
                continue;
            }
            if (c == ')') {
                if (depth == 0) {
                    return false;
                }
                ++i;
                return true;
            }
            if (c == '(') {
                ++i;
                std::string inner;
                if (!parse(i, inner, depth + 1)) {
                    return false;
                }
                const size_t call_at = name_at;
                const bool call = call_at != std::string::npos;
                name_at = std::string::npos;
                bool blank = true;
                for (char k : inner) {
                    blank = blank && std::isspace(static_cast<unsigned char>(k)) != 0;
                }
                if (blank) {
                    // `time()`: as written.
                    out += '(';
                    out += inner;
                    out += ')';
                    continue;
                }
                if (!call && inner.front() == kOpen && inner.back() == kClose &&
                    inner.find(kOpen, 1) == std::string::npos) {
                    // A group of one group, `((a+b))`: that group, already
                    // counted.
                    out += inner;
                    continue;
                }
                std::string body;
                if (call) {
                    body = out.substr(call_at); // the name, and any space after it
                    out.erase(call_at);
                }
                body += '(';
                body += inner;
                body += ')';
                auto [it, fresh] = ids_.emplace(body, bodies_.size());
                if (fresh) {
                    bodies_.push_back(body);
                    count_.push_back(0);
                }
                ++count_[it->second];
                out += kOpen;
                out += std::to_string(it->second);
                out += kClose;
                continue;
            }
            if (starts_number(text_, i)) {
                const size_t j = skip_number_at(text_, i);
                out.append(text_, i, j - i);
                i = j;
                name_at = std::string::npos;
                continue;
            }
            if (ident_start(c)) {
                size_t j = i;
                while (j < text_.size() && ident_char(text_[j])) {
                    ++j;
                }
                name_at = out.size();
                out.append(text_, i, j - i);
                i = j;
                continue;
            }
            out += c;
            ++i;
            name_at = std::string::npos;
        }
        return depth == 0;
    }

    // `body` as ExprTk will read it in the program: each repeated group in it
    // as its name, each other one written out. Every one is, `in_full`.
    std::string held(const std::string &body, bool in_full) const {
        std::string out;
        out.reserve(body.size());
        for (size_t i = 0; i < body.size(); ++i) {
            if (body[i] != kOpen) {
                out += body[i];
                continue;
            }
            const size_t end = body.find(kClose, i);
            const size_t id = std::stoul(body.substr(i + 1, end - i - 1));
            i = end;
            if (repeated(id) && !in_full) {
                out += '(';
                out += prefix_;
                out += std::to_string(id);
                out += ')';
            } else {
                out += held(bodies_[id], in_full || in_full_[id] != 0);
            }
        }
        return out;
    }

    // `body` with each group and call written back: a shared one as its
    // variable (defined into `defs` first, after the ones it reads), the others
    // as they were. Every one is as it was, `in_full`.
    std::string expand(const std::string &body, std::string &defs, bool in_full) {
        std::string out;
        out.reserve(body.size());
        for (size_t i = 0; i < body.size(); ++i) {
            if (body[i] != kOpen) {
                out += body[i];
                continue;
            }
            const size_t end = body.find(kClose, i);
            const size_t id = std::stoul(body.substr(i + 1, end - i - 1));
            i = end;
            if (shared(id) && !in_full) {
                const std::string name = prefix_ + std::to_string(id);
                if (defined_[id] == 0) {
                    const std::string value = expand(bodies_[id], defs, in_full_[id] != 0);
                    defs += "var " + name + " := " + value + ";\n";
                    defined_[id] = 1;
                }
                out += '(';
                out += name;
                out += ')';
            } else {
                out += expand(bodies_[id], defs, in_full || in_full_[id] != 0);
            }
        }
        return out;
    }
};

} // namespace

int ExprTkEvaluator::compile_preprocessed_shared(const std::string &preprocessed_expr) {
    GroupSharer sharer(preprocessed_expr);
    // The repeated groups, each a constant or a variable as the program reads
    // it, for the sharer's questions to ExprTk.
    Impl::SymbolTable held;
    const std::string program = sharer.program(
        [this](const std::string &name) { return impl_->symbol_table.symbol_exists(name); },
        [&held](const std::string &name, bool constant, double value) {
            if (constant) {
                held.add_constant(name, value);
            } else {
                held.create_variable(name, 0.0);
            }
        },
        [this, &held](const std::string &text, double &value) {
            Impl::Expression group;
            group.register_symbol_table(impl_->symbol_table);
            group.register_symbol_table(held);
            if (!impl_->acquire_parser().compile(text, group) ||
                !exprtk::expression_helper<double>::is_literal(group)) {
                return false;
            }
            value = group.value();
            return true;
        });
    if (program.empty()) {
        return compile_preprocessed(preprocessed_expr);
    }
    Impl::Expression expression;
    expression.register_symbol_table(impl_->symbol_table);
    Impl::Parser &parser = impl_->acquire_parser();
    if (!parser.compile(program, expression)) {
        // Not one this reads as it does: compiled as it is, which raises
        // where the text itself does not compile.
        return compile_preprocessed(preprocessed_expr);
    }
    const int id = static_cast<int>(impl_->expressions.size());
    impl_->expressions.push_back(std::move(expression));
    impl_->preprocessed_strings.push_back(preprocessed_expr);
    impl_->shared_programs.emplace(id, program);
    return id;
}

std::string ExprTkEvaluator::shared_program(int expr_id) const {
    auto it = impl_->shared_programs.find(expr_id);
    return it != impl_->shared_programs.end() ? it->second : std::string();
}

const std::string &ExprTkEvaluator::preprocessed_expr(int expr_id) const {
    if (expr_id < 0 || expr_id >= static_cast<int>(impl_->preprocessed_strings.size())) {
        throw std::runtime_error("Invalid expression ID: " + std::to_string(expr_id));
    }
    return impl_->preprocessed_strings[expr_id];
}

std::vector<const double *> ExprTkEvaluator::referenced_variable_addresses(int expr_id) const {
    std::vector<const double *> out;
    if (expr_id < 0 || expr_id >= static_cast<int>(impl_->preprocessed_strings.size())) {
        return out;
    }
    // Collect the variable identifiers referenced by the (already remapped)
    // preprocessed string, then resolve each through this evaluator's symbol
    // table to the address it was bound to via define_variable. Names not
    // registered as variables (constants, functions) resolve to null and are
    // skipped, so the result contains only model-variable addresses.
    //
    // The text is re-parsed against this evaluator's own symbol table (so
    // built-in and user functions such as time() resolve instead of stopping
    // the parse — a trigger like `time() >= t_dose` must still report t_dose)
    // by a parser configured exactly as the one that compiled it. ExprTk's
    // exprtk::collect_variables() cannot be used: it builds a default parser
    // whose stack-depth limit is ~10x lower than ours, and on failure it
    // returns false, which this function used to turn into "reads no
    // variables". Every caller takes an empty result to mean the expression is
    // independent of the model — a fixed-time trigger, a zero jump sensitivity,
    // a constant delay — so an expression past ~197 nested if()s or ~65 nested
    // parentheses silently lost its dt*/dp term or its jump (issue #779).
    // A re-parse that fails now raises instead: an unknown dependency set must
    // not read as an empty one.
    //
    // It is re-read by the parser that compiled it, with the collection
    // switched on for this one compile: a parser built per call was most of
    // the cost of the walks that call this, a few hundred of them on a
    // model's first SSA run (issue #2349), and a second one kept per evaluator
    // would hold some 450 KB on every clone of a batch. compile() clears what
    // the last compile collected; the flag goes back however this one ends.
    Impl::Parser &collector = impl_->acquire_parser();
    struct Collecting {
        Impl::Parser &p;
        const bool was;
        explicit Collecting(Impl::Parser &q) : p(q), was(q.dec().collect_variables()) {
            p.dec().collect_variables() = true;
        }
        ~Collecting() { p.dec().collect_variables() = was; }
        Collecting(const Collecting &) = delete;
        Collecting &operator=(const Collecting &) = delete;
    };
    std::deque<Impl::Parser::dependent_entity_collector::symbol_t> symbols;
    {
        const Collecting collecting(collector);
        Impl::Expression scratch;
        scratch.register_symbol_table(impl_->symbol_table);
        // A draw compiled only in an event assignment, which is read again here.
        if (impl_->drawing_expressions.count(expr_id) != 0) {
            scratch.register_symbol_table(impl_->draws());
        }
        const std::string &text = impl_->preprocessed_strings[expr_id];
        if (!collector.compile(text, scratch)) {
            throw std::runtime_error(
                "ExprTk: could not re-parse expression '" + text +
                "' to collect the model variables it reads (" + collector.error() +
                "). Its dependencies are unknown, so it cannot be classified for sensitivity "
                "analysis.");
        }
        collector.dec().symbols(symbols);
    }
    std::unordered_set<const double *> seen;
    out.reserve(symbols.size());
    for (const auto &sym : symbols) {
        if (impl_->constant_symbol_names.count(sym.first) != 0) {
            continue;
        }
        auto *var = impl_->symbol_table.get_variable(sym.first);
        if (var != nullptr && seen.insert(&var->ref()).second) {
            out.push_back(&var->ref());
        }
    }
    return out;
}

int ExprTkEvaluator::n_expressions() const { return static_cast<int>(impl_->expressions.size()); }

double ExprTkEvaluator::evaluate(int expr_id) {
    if (expr_id < 0 || expr_id >= static_cast<int>(impl_->expressions.size())) {
        throw std::runtime_error("Invalid expression ID: " + std::to_string(expr_id));
    }
    return impl_->expressions[expr_id].value();
}

void ExprTkEvaluator::set_time_ptr(double *time_addr) { impl_->set_time_ptr(time_addr); }

void ExprTkEvaluator::set_nonfinite_warnings_muted(bool muted) {
    impl_->nonfinite_warner.muted = muted;
}

// ─── Clone support ───────────────────────────────────────────────────────────

ExprTkEvaluator::ExprTkEvaluator(ExprTkEvaluator &&) noexcept = default;
ExprTkEvaluator &ExprTkEvaluator::operator=(ExprTkEvaluator &&) noexcept = default;

const void *ExprTkEvaluator::parser_identity() const { return impl_->parser.get(); }

std::unique_ptr<ExprTkEvaluator> ExprTkEvaluator::clone_empty() const {
    // Nothing is carried over — not the parser (issue #257), not the symbol
    // table, not the expression list. The caller re-registers and re-compiles.
    return std::make_unique<ExprTkEvaluator>();
}

// ─── The same expressions on dual numbers (issue #1330) ──────────────────────
//
// The built-ins ExprTkEvaluator registers, on duals: each value is the double
// its double twin above returns, and the derivative is that value's. A step
// function (rint, round, sign) meets a tie where its argument sits on a jump
// and moves (bngsim/dual.hpp).
//
// Each is a template over the dual it is evaluated on, D: a Dual, or a
// LeadDual, which holds a leading term as well (issue #2279).

template <class D> struct DualMratioFunction : public exprtk::ifunction<D> {
    DualMratioFunction() : exprtk::ifunction<D>(3) { this->allow_zero_parameters() = false; }
    // d/dz is mratio_dz, the compiled code's. Neither a nor b has a derivative
    // of that kind (issue #457), so a direction that moves either has none:
    // NaN, which the caller reads as no exact derivative.
    D operator()(const D &a, const D &b, const D &z) override {
        const double value = expr_compat::mratio(a.v, b.v, z.v);
        if (a.d != 0.0 || b.d != 0.0) {
            return D(value, std::numeric_limits<double>::quiet_NaN());
        }
        return D(value, z.d == 0.0 ? 0.0 : expr_compat::mratio_dz(a.v, b.v, z.v) * z.d);
    }
};

template <class D> struct DualLnFunction : public exprtk::ifunction<D> {
    DualLnFunction() : exprtk::ifunction<D>(1) {}
    D operator()(const D &x) override { return bngsim::dualmath::log(x); }
};

// BNG's floor(x + 0.5): constant between halves, jumping up at each.
template <class D> struct DualRintFunction : public exprtk::ifunction<D> {
    DualRintFunction() : exprtk::ifunction<D>(1) {}
    D operator()(const D &x) override {
        return dualmath::dual_step(
            x, [](double u) { return expr_compat::rint(u); },
            [](double u) { return std::floor(u + 0.5) == u + 0.5; },
            [](double u, bool up) {
                return up ? expr_compat::rint(u) : expr_compat::rint(u) - 1.0;
            });
    }
};

// C's round, a half away from zero: jumping at each half, up above zero and
// down below it.
template <class D> struct DualRoundFunction : public exprtk::ifunction<D> {
    DualRoundFunction() : exprtk::ifunction<D>(1) {}
    D operator()(const D &x) override {
        return dualmath::dual_step(
            x, [](double u) { return std::round(u); },
            [](double u) { return std::fabs(u) - std::floor(std::fabs(u)) == 0.5; },
            [](double u, bool up) {
                const double r = std::round(u);
                if (u > 0.0) {
                    return up ? r : r - 1.0;
                }
                return up ? r + 1.0 : r;
            });
    }
};

template <class D> struct DualSignFunction : public exprtk::ifunction<D> {
    DualSignFunction() : exprtk::ifunction<D>(1) {}
    D operator()(const D &x) override { return bngsim::dualmath::sgn(x); }
};

template <class D> struct DualTgammaFunction : public exprtk::ifunction<D> {
    DualTgammaFunction() : exprtk::ifunction<D>(1) {}
    D operator()(const D &x) override { return bngsim::dualmath::tgamma(x); }
};

template <class D> struct DualTimeFunction : public exprtk::ifunction<D> {
    D *time_ptr = nullptr;
    DualTimeFunction() : exprtk::ifunction<D>(0) { this->allow_zero_parameters() = true; }
    D operator()() override { return time_ptr ? *time_ptr : D(0.0); }
};

template <class D> struct DualFunc0Adapter : public exprtk::ifunction<D> {
    std::function<D()> fn;
    explicit DualFunc0Adapter(std::function<D()> f) : exprtk::ifunction<D>(0), fn(std::move(f)) {
        this->allow_zero_parameters() = true;
    }
    D operator()() override { return fn(); }
};

template <class D> struct DualEvaluatorImpl {
    using SymbolTable = exprtk::symbol_table<D>;
    using Expression = exprtk::expression<D>;
    using Parser = exprtk::parser<D>;

    SymbolTable symbol_table;
    // Its own, built on the first compile, for the reasons ExprTkEvaluator's
    // is (issue #257).
    std::unique_ptr<Parser> parser;
    std::vector<Expression> expressions;

    DualMratioFunction<D> mratio_func;
    DualLnFunction<D> ln_func;
    DualRintFunction<D> rint_func;
    DualRoundFunction<D> round_func;
    DualSignFunction<D> sign_func;
    DualTgammaFunction<D> tgamma_func;
    DualTimeFunction<D> time_func;
    std::vector<std::unique_ptr<exprtk::ifunction<D>>> user_functions;

    // ExprTkEvaluator::Impl::init_builtins, key for key.
    DualEvaluatorImpl() {
        const auto constant = [&](const std::string &name, double value) {
            symbol_table.add_constant(expr_compat::compute_registration_name(name), D(value));
        };
        constant("_pi", 3.14159265358979323846);
        constant("_e", 2.71828182845904523536);
        constant("_NA", 6.02214076e23);
        constant("_kB", 1.380649e-23);
        constant("_R", 8.314462618153241);
        constant("_h", 6.62607015e-34);
        constant("_F", 96485.33212331002);
        symbol_table.add_function("ln", ln_func);
        symbol_table.add_function("rint", rint_func);
        symbol_table.add_reserved_function("round", round_func);
        symbol_table.add_function("sign", sign_func);
        symbol_table.add_function("tgamma", tgamma_func);
        symbol_table.add_function("mratio", mratio_func);
        symbol_table.add_function("time", time_func);
    }

    // ExprTkEvaluator::Impl::configure_parser, setting for setting.
    Parser &acquire_parser() {
        if (!parser) {
            parser = std::make_unique<Parser>();
            parser->settings().set_max_stack_depth(4096);
            parser->settings().disable_base_function(Parser::settings_t::e_bf_round);
            expr_compat::disable_non_bngl_control_structures(*parser);
            expr_compat::compute_as_written(*parser);
        }
        return *parser;
    }

    bool define_function(const std::string &name, std::function<D()> fn) {
        auto adapter = std::make_unique<DualFunc0Adapter<D>>(std::move(fn));
        if (!symbol_table.add_function(name, *adapter)) {
            return false;
        }
        user_functions.push_back(std::move(adapter));
        return true;
    }

    int compile_preprocessed(const std::string &preprocessed_expr) {
        Expression expression;
        expression.register_symbol_table(symbol_table);
        Parser &p = acquire_parser();
        if (!p.compile(preprocessed_expr, expression)) {
            throw std::runtime_error("ExprTk (dual) compilation failed for expression: '" +
                                     preprocessed_expr + "' — " + p.error());
        }
        const int id = static_cast<int>(expressions.size());
        expressions.push_back(std::move(expression));
        return id;
    }
};

// The evaluator's members, for each of the two duals (bngsim/expression.hpp):
// specializations, which are ordinary functions that a call reaches directly.
// A member of the template instantiated is a weak symbol, reached through a
// stub (macOS), and evaluate() is called for every expression of every
// direction: main's fills cost a few percent less than that (issue #2279).
#define BNGSIM_DUAL_EVALUATOR(D)                                                                   \
    template <> struct BasicExprTkDualEvaluator<D>::Impl : DualEvaluatorImpl<D> {};                \
    template <>                                                                                    \
    BasicExprTkDualEvaluator<D>::BasicExprTkDualEvaluator() : impl_(std::make_unique<Impl>()) {}   \
    template <> BasicExprTkDualEvaluator<D>::~BasicExprTkDualEvaluator() {}                        \
    template <>                                                                                    \
    bool BasicExprTkDualEvaluator<D>::try_define_variable(const std::string &name, D *addr) {      \
        return impl_->symbol_table.add_variable(expr_compat::compute_registration_name(name),      \
                                                *addr);                                            \
    }                                                                                              \
    template <>                                                                                    \
    bool BasicExprTkDualEvaluator<D>::define_function(const std::string &name,                     \
                                                      std::function<D()> fn) {                     \
        return impl_->define_function(name, std::move(fn));                                        \
    }                                                                                              \
    template <>                                                                                    \
    int BasicExprTkDualEvaluator<D>::compile_preprocessed(const std::string &preprocessed_expr) {  \
        return impl_->compile_preprocessed(preprocessed_expr);                                     \
    }                                                                                              \
    template <> D BasicExprTkDualEvaluator<D>::evaluate(int expr_id) {                             \
        if (expr_id < 0 || expr_id >= static_cast<int>(impl_->expressions.size())) {               \
            throw std::runtime_error("Invalid dual expression ID: " + std::to_string(expr_id));    \
        }                                                                                          \
        return impl_->expressions[static_cast<std::size_t>(expr_id)].value();                      \
    }                                                                                              \
    template <> void BasicExprTkDualEvaluator<D>::set_time_ptr(D *time_addr) {                     \
        impl_->time_func.time_ptr = time_addr;                                                     \
    }
BNGSIM_DUAL_EVALUATOR(Dual)
BNGSIM_DUAL_EVALUATOR(LeadDual)
#undef BNGSIM_DUAL_EVALUATOR

// ─── Reserved names ──────────────────────────────────────────────────────────

ReservedNames reserved_names() {
    ReservedNames names;
    names.constants = {"_pi", "_e", "_kB", "_NA", "_R", "_h", "_F"};
    names.functions = {"time",  "sin",   "cos",   "tan",    "asin",  "acos", "atan",  "sinh",
                       "cosh",  "tanh",  "asinh", "acosh",  "atanh", "exp",  "log",   "ln",
                       "log2",  "log10", "sqrt",  "abs",    "floor", "ceil", "round", "rint",
                       "trunc", "min",   "max",   "clamp",  "avg",   "sum",  "erf",   "erfc",
                       "sign",  "sgn",   "if",    "mratio", "tgamma"};
    // The distrib draws (issue #2351), callable in an event assignment.
    for (const DistribSpec &spec : kDistribSpecs) {
        names.functions.emplace_back(spec.name);
    }
    return names;
}

} // namespace bngsim
