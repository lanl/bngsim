// bngsim/include/bngsim/exprtk_as_written.hpp — ExprTk computing arithmetic in
// the order the text gives it
//
// ExprTk regroups arithmetic when it parses: `(a/b)/c` becomes `a/(b*c)`,
// `(c0*v)*c1` becomes `(c0*c1)*v`, `(a-b)-c` becomes `a-(b+c)`, and about a
// hundred more. Each is the same number in exact arithmetic, and in doubles
// another one: a last bit off as a rule, and `y/b/a` finite where the text as
// written overflows. The generated C computes the text as written, so a
// compiled and an interpreted run parted there, and so did a state switch's
// condition and the residual that stands for it, where a repeated group had
// become a variable and ExprTk regrouped what read it another way.
//
// Include this instead of exprtk.hpp, and call compute_as_written() on every
// parser. ExprTk then does each operation of the text, on the operands the
// text gives it, in the text's order. What it still does when it parses:
//
//   * it folds an operation on constants, to the double the operation gives;
//   * it raises to a constant integer power by repeated multiplication, as the
//     generated C does;
//   * it drops a constant 0 or 1 where that changes no finite value: `0*x` is
//     0, `x/0` NaN, `1*x` and `x+0` are `x`.
//
// The regroupings are turned off in three places, since ExprTk has a setting
// for most of them but not for all:
//
//   * its strength reduction, a setting, which is the bulk of them;
//   * the tests by which it finds a constant next to an operation on another
//     constant (`c0*(c1*f)`), or a negation next to an operation (`-x - y` as
//     `-(x + y)`, which gives a zero the other sign). They are function
//     templates, specialized here to find none;
//   * the entry of its table of three-operand forms that computes `(a-b)-c` as
//     `a-(b+c)`. The function that fills the table is specialized here to fill
//     it without that entry.
//
// The specializations hold for every parser of the type in the program, so
// every translation unit that compiles ExprTk has to include this one: with the
// plain header in one of them, the linker would keep either version. The
// vendored header itself is unchanged (scripts/EXPRTK_VENDORING.md).
#pragma once

#include "exprtk.hpp"

namespace bngsim {
namespace expr_compat {

// ExprTk's load_sf3_map() without its `(t-t)-t` entry: each three-operand form
// under the text it is written as.
template <class T, class Map> void load_sf3_map_as_written(Map &map) {
    using Entry = typename Map::mapped_type;
#define BNGSIM_SF3(N)                                                                              \
    map[exprtk::details::sf##N##_op<T>::id()] =                                                    \
        Entry(exprtk::details::sf##N##_op<T>::process, exprtk::details::e_sf##N)
    BNGSIM_SF3(00);
    BNGSIM_SF3(01);
    BNGSIM_SF3(02);
    BNGSIM_SF3(03);
    BNGSIM_SF3(04);
    BNGSIM_SF3(05);
    BNGSIM_SF3(06);
    BNGSIM_SF3(07);
    BNGSIM_SF3(08);
    BNGSIM_SF3(09);
    BNGSIM_SF3(10);
    BNGSIM_SF3(11);
    BNGSIM_SF3(12);
    BNGSIM_SF3(13);
    BNGSIM_SF3(14);
    BNGSIM_SF3(15);
    BNGSIM_SF3(16);
    BNGSIM_SF3(17);
    BNGSIM_SF3(18);
    BNGSIM_SF3(19);
    BNGSIM_SF3(20);
    BNGSIM_SF3(21);
    BNGSIM_SF3(22);
    BNGSIM_SF3(23);
    BNGSIM_SF3(24);
    BNGSIM_SF3(25);
    BNGSIM_SF3(26);
    BNGSIM_SF3(27);
    BNGSIM_SF3(28);
    BNGSIM_SF3(29);
    BNGSIM_SF3(30);
#undef BNGSIM_SF3
}

// Turns off the regroupings ExprTk has a setting for. Every parser bngsim
// builds goes through this, the host's and the vendored NFsim shim's.
template <class Parser> void compute_as_written(Parser &parser) {
    parser.settings().disable_strength_reduction();
}

} // namespace expr_compat
} // namespace bngsim

// The specializations for ExprTk on the type T, wanted before anything uses its
// parser. The engine's dual numbers have theirs in src/expression.cpp.
#define BNGSIM_EXPRTK_AS_WRITTEN(T)                                                                \
    namespace exprtk {                                                                             \
    namespace details {                                                                            \
    template <> inline bool is_cob_node<T>(const expression_node<T> *) { return false; }           \
    template <> inline bool is_boc_node<T>(const expression_node<T> *) { return false; }           \
    template <> inline bool is_uv_node<T>(const expression_node<T> *) { return false; }            \
    template <> inline bool is_neg_unary_node<T>(const expression_node<T> *) { return false; }     \
    }                                                                                              \
    template <> inline void parser<T>::load_sf3_map(sf3_map_t &map) {                              \
        bngsim::expr_compat::load_sf3_map_as_written<T>(map);                                      \
    }                                                                                              \
    }

BNGSIM_EXPRTK_AS_WRITTEN(double)
