// bngsim/src/exprtk_dual.hpp — ExprTk on bngsim::Dual (issue #1330)
//
// ExprTk is templated on its number type and dispatches every function it
// evaluates through a tag, number_type<T>::type, to an overload of `*_impl`
// for that tag. A Dual gets its own tag, and an overload of each: the value
// is the double ExprTk's real-type overload computes, written as it writes it,
// and the derivative is that value's along the dual's direction (dual.hpp).
// Every call ExprTk makes with the tag is unqualified, so these are found by
// argument-dependent lookup where the templates are instantiated for Dual.
//
// Each is a template over the two duals (BasicDual<L>: Dual, and LeadDual,
// which holds a leading term as well, issue #2279), under the one tag, so
// that both evaluate a law by the same statements.
//
// Included by src/expression.cpp only, after exprtk.hpp, so that the one
// translation unit that compiles ExprTk compiles it for every type.
#pragma once

#include "exprtk_dual_pre.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace exprtk {
namespace details {
namespace numeric {
namespace details {

struct dual_type_tag {
    dual_type_tag() {}
};

template <bool L> struct number_type<bngsim::BasicDual<L>> {
    typedef dual_type_tag type;
    number_type() {}
};

// ExprTk's real epsilon, for equal() and not_equal().
template <bool L> struct epsilon_type<bngsim::BasicDual<L>> {
    static inline bngsim::BasicDual<L> value() { return bngsim::BasicDual<L>(0.000000000100); }
};

using bngsim::BasicDual;

template <bool L> inline bool is_nan_impl(const BasicDual<L> v, dual_type_tag) {
    return v.v != v.v;
}
template <bool L> inline int to_int32_impl(const BasicDual<L> v, dual_type_tag) {
    return static_cast<int>(v.v);
}
template <bool L> inline _int64_t to_int64_impl(const BasicDual<L> v, dual_type_tag) {
    return static_cast<_int64_t>(v.v);
}
template <bool L> inline _uint64_t to_uint64_impl(const BasicDual<L> v, dual_type_tag) {
    return static_cast<_uint64_t>(v.v);
}
template <bool L> inline bool is_integer_impl(const BasicDual<L> &v, dual_type_tag) {
    return std::fmod(v.v, 1.0) == 0.0;
}

template <bool L> inline BasicDual<L> abs_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::abs(v);
}
// std::min / std::max, as ExprTk's: the first argument unless the second is
// strictly below (above) it; a tie is met in the comparison.
template <bool L>
inline BasicDual<L> min_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return std::min<BasicDual<L>>(v0, v1);
}
template <bool L>
inline BasicDual<L> max_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return std::max<BasicDual<L>>(v0, v1);
}

// equal() and not_equal(): equal to within ExprTk's epsilon of the larger
// magnitude (at least 1). Constant on either side of the band's edge, which no
// state is on but by accident, so a derivative of 0 and no tie.
template <bool L> inline bool dual_within_epsilon(const BasicDual<L> &v0, const BasicDual<L> &v1) {
    const double eps = 0.000000000100;
    const double a = (v0.v - v1.v) < 0.0 ? -(v0.v - v1.v) : (v0.v - v1.v);
    const double m0 = v0.v < 0.0 ? -v0.v : v0.v;
    const double m1 = v1.v < 0.0 ? -v1.v : v1.v;
    return a <= std::max(1.0, std::max(m0, m1)) * eps;
}
template <bool L>
inline BasicDual<L> equal_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return dual_within_epsilon(v0, v1) ? BasicDual<L>(1.0) : BasicDual<L>(0.0);
}
template <bool L>
inline BasicDual<L> nequal_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    const double eps = 0.000000000100;
    const double a = (v0.v - v1.v) < 0.0 ? -(v0.v - v1.v) : (v0.v - v1.v);
    const double m0 = v0.v < 0.0 ? -v0.v : v0.v;
    const double m1 = v1.v < 0.0 ? -v1.v : v1.v;
    return (a > std::max(1.0, std::max(m0, m1)) * eps) ? BasicDual<L>(1.0) : BasicDual<L>(0.0);
}

template <bool L>
inline BasicDual<L> modulus_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return bngsim::dualmath::fmod(v0, v1);
}
template <bool L>
inline BasicDual<L> pow_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return bngsim::dualmath::pow(v0, v1);
}
template <bool L>
inline BasicDual<L> logn_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return bngsim::dualmath::log(v0) / bngsim::dualmath::log(v1);
}
template <bool L> inline BasicDual<L> trunc_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::trunc(v);
}
template <bool L>
inline BasicDual<L> root_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    if (v0 < BasicDual<L>(0.0)) {
        return (v1 == trunc_impl(v1, dual_type_tag())) &&
                       (modulus_impl(v1, BasicDual<L>(2.0), dual_type_tag()) != BasicDual<L>(0.0))
                   ? -bngsim::dualmath::pow(abs_impl(v0, dual_type_tag()), BasicDual<L>(1.0) / v1)
                   : BasicDual<L>(std::numeric_limits<double>::quiet_NaN());
    }
    return bngsim::dualmath::pow(v0, BasicDual<L>(1.0) / v1);
}
template <bool L> inline BasicDual<L> round_impl(const BasicDual<L> v, dual_type_tag) {
    return (v < BasicDual<L>(0.0)) ? bngsim::dualmath::ceil(v - BasicDual<L>(0.5))
                                   : bngsim::dualmath::floor(v + BasicDual<L>(0.5));
}
template <bool L>
inline BasicDual<L> roundn_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    const int index =
        std::max<int>(0, std::min<int>(static_cast<int>(exprtk::details::pow10_size) - 1,
                                       static_cast<int>(std::floor(v1.v))));
    const BasicDual<L> p10 = BasicDual<L>(exprtk::details::pow10[index]);
    if (v0 < BasicDual<L>(0.0)) {
        return bngsim::dualmath::ceil((v0 * p10) - BasicDual<L>(0.5)) / p10;
    }
    return bngsim::dualmath::floor((v0 * p10) + BasicDual<L>(0.5)) / p10;
}
template <bool L>
inline BasicDual<L> hypot_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return bngsim::dualmath::sqrt((v0 * v0) + (v1 * v1));
}
template <bool L>
inline BasicDual<L> atan2_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return bngsim::dualmath::atan2(v0, v1);
}
template <bool L>
inline BasicDual<L> shr_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return v0 * (BasicDual<L>(1.0) /
                 BasicDual<L>(std::pow(2.0, static_cast<double>(static_cast<int>(v1.v)))));
}
template <bool L>
inline BasicDual<L> shl_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return v0 * BasicDual<L>(std::pow(2.0, static_cast<double>(static_cast<int>(v1.v))));
}
template <bool L> inline BasicDual<L> sgn_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::sgn(v);
}

// The logical operators read their operands' truth as ExprTk does, through
// operator!= against 0, which meets a tie at an operand of exactly 0 that
// moves.
template <bool L> inline bool dual_true(const BasicDual<L> &v) {
    return exprtk::details::is_true(v);
}
template <bool L>
inline BasicDual<L> and_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return (dual_true(v0) && dual_true(v1)) ? BasicDual<L>(1.0) : BasicDual<L>(0.0);
}
template <bool L>
inline BasicDual<L> nand_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return (!dual_true(v0) || !dual_true(v1)) ? BasicDual<L>(1.0) : BasicDual<L>(0.0);
}
template <bool L>
inline BasicDual<L> or_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return (dual_true(v0) || dual_true(v1)) ? BasicDual<L>(1.0) : BasicDual<L>(0.0);
}
template <bool L>
inline BasicDual<L> nor_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return (!dual_true(v0) && !dual_true(v1)) ? BasicDual<L>(1.0) : BasicDual<L>(0.0);
}
template <bool L>
inline BasicDual<L> xor_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    return (!dual_true(v0) != !dual_true(v1)) ? BasicDual<L>(1.0) : BasicDual<L>(0.0);
}
template <bool L>
inline BasicDual<L> xnor_impl(const BasicDual<L> v0, const BasicDual<L> v1, dual_type_tag) {
    const bool t0 = dual_true(v0);
    const bool t1 = dual_true(v1);
    return ((t0 && t1) || (!t0 && !t1)) ? BasicDual<L>(1.0) : BasicDual<L>(0.0);
}

template <bool L> inline BasicDual<L> erf_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::erf(v);
}
template <bool L> inline BasicDual<L> erfc_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::erfc(v);
}
template <bool L> inline BasicDual<L> ncdf_impl(const BasicDual<L> v, dual_type_tag) {
    return BasicDual<L>(0.5) *
           erfc_impl(-(v / BasicDual<L>(numeric::constant::sqrt2)), dual_type_tag());
}
template <bool L> inline BasicDual<L> sinc_impl(const BasicDual<L> v, dual_type_tag) {
    if (std::abs(v.v) >= std::numeric_limits<double>::epsilon()) {
        return bngsim::dualmath::sin(v) / v;
    }
    // Not the constant BasicDual<L>(1.0): sinc moves with v, at its second order.
    return BasicDual<L>(1.0, 0.0);
}
template <bool L> inline BasicDual<L> acosh_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::acosh(v);
}
template <bool L> inline BasicDual<L> asinh_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::asinh(v);
}
template <bool L> inline BasicDual<L> atanh_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::atanh(v);
}
template <bool L> inline BasicDual<L> expm1_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::expm1(v);
}
template <bool L> inline BasicDual<L> log1p_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::log1p(v);
}
template <bool L> inline BasicDual<L> acos_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::acos(v);
}
template <bool L> inline BasicDual<L> asin_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::asin(v);
}
template <bool L> inline BasicDual<L> atan_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::atan(v);
}
template <bool L> inline BasicDual<L> ceil_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::ceil(v);
}
template <bool L> inline BasicDual<L> cos_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::cos(v);
}
template <bool L> inline BasicDual<L> cosh_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::cosh(v);
}
template <bool L> inline BasicDual<L> exp_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::exp(v);
}
template <bool L> inline BasicDual<L> floor_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::floor(v);
}
template <bool L> inline BasicDual<L> log_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::log(v);
}
template <bool L> inline BasicDual<L> log10_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::log10(v);
}
template <bool L> inline BasicDual<L> log2_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::log(v) / BasicDual<L>(numeric::constant::log2);
}
template <bool L> inline BasicDual<L> neg_impl(const BasicDual<L> v, dual_type_tag) { return -v; }
template <bool L> inline BasicDual<L> pos_impl(const BasicDual<L> v, dual_type_tag) { return +v; }
template <bool L> inline BasicDual<L> sin_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::sin(v);
}
template <bool L> inline BasicDual<L> sinh_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::sinh(v);
}
template <bool L> inline BasicDual<L> sqrt_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::sqrt(v);
}
template <bool L> inline BasicDual<L> tan_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::tan(v);
}
template <bool L> inline BasicDual<L> tanh_impl(const BasicDual<L> v, dual_type_tag) {
    return bngsim::dualmath::tanh(v);
}
template <bool L> inline BasicDual<L> cot_impl(const BasicDual<L> v, dual_type_tag) {
    return BasicDual<L>(1.0) / bngsim::dualmath::tan(v);
}
template <bool L> inline BasicDual<L> sec_impl(const BasicDual<L> v, dual_type_tag) {
    return BasicDual<L>(1.0) / bngsim::dualmath::cos(v);
}
template <bool L> inline BasicDual<L> csc_impl(const BasicDual<L> v, dual_type_tag) {
    return BasicDual<L>(1.0) / bngsim::dualmath::sin(v);
}
template <bool L> inline BasicDual<L> r2d_impl(const BasicDual<L> v, dual_type_tag) {
    return v * BasicDual<L>(numeric::constant::_180_pi);
}
template <bool L> inline BasicDual<L> d2r_impl(const BasicDual<L> v, dual_type_tag) {
    return v * BasicDual<L>(numeric::constant::pi_180);
}
template <bool L> inline BasicDual<L> d2g_impl(const BasicDual<L> v, dual_type_tag) {
    return v * BasicDual<L>(10.0 / 9.0);
}
template <bool L> inline BasicDual<L> g2d_impl(const BasicDual<L> v, dual_type_tag) {
    return v * BasicDual<L>(9.0 / 10.0);
}
template <bool L> inline BasicDual<L> notl_impl(const BasicDual<L> v, dual_type_tag) {
    return dual_true(v) ? BasicDual<L>(0.0) : BasicDual<L>(1.0);
}
template <bool L> inline BasicDual<L> frac_impl(const BasicDual<L> v, dual_type_tag) {
    return v - trunc_impl(v, dual_type_tag());
}

template <typename T> inline T const_pi_impl(dual_type_tag) { return T(numeric::constant::pi); }
template <typename T> inline T const_e_impl(dual_type_tag) { return T(numeric::constant::e); }
template <typename T> inline T const_qnan_impl(dual_type_tag) {
    return T(std::numeric_limits<double>::quiet_NaN());
}

// A literal reads as ExprTk reads it for a double, with no derivative, so that
// a number in a law is the same number on both.
template <typename Iterator, bool L>
inline bool string_to_real(Iterator &itr_external, const Iterator end, BasicDual<L> &t,
                           dual_type_tag) {
    double value = 0.0;
    const bool ok = exprtk::details::string_to_real<Iterator, double>(itr_external, end, value,
                                                                      real_type_tag());
    t = BasicDual<L>(value);
    return ok;
}

} // namespace details
} // namespace numeric
} // namespace details
} // namespace exprtk
