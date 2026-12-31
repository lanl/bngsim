// See hypot_corner.hpp.

#include "hypot_corner.hpp"

#include "bngsim/types.hpp"
#include "held_engine.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace bngsim {

namespace {

// A column that moves u or v by no more than this part of the terms it is the sum of does
// not move it: what is left of u = X - ks/kd at rest, where ks moves both terms alike, by
// the solve for a steady state's columns, or by a run's at a tight tolerance.
constexpr double kColumnStill = 1e-6;
// And at another tolerance, so many of its relative tolerances, which the columns' errors add up to.
constexpr double kColumnStillTolerances = 100.0;

// A u or v that is no larger is 0, and one that moves no faster stays. hypot squares them, and
// has no digits left of a square of 1e-162: well above that, for the partials lose theirs first.
constexpr double kNothing = 1e-150;

bool calls_hypot(const std::string &text) {
    static const std::string name = "hypot";
    const auto in_a_name = [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_' || c == '.';
    };
    for (std::size_t at = text.find(name); at != std::string::npos; at = text.find(name, at + 1)) {
        const std::size_t after = text.find_first_not_of(" \t", at + name.size());
        if ((at == 0 || !in_a_name(text[at - 1])) && after != std::string::npos &&
            text[after] == '(')
            return true;
    }
    return false;
}

// The weight of species `i` in a sum, from -1 to 1. No two species have one.
double weight(double irrational, std::size_t i) {
    const double turns = static_cast<double>(i + 1) * irrational;
    return 2.0 * (turns - std::floor(turns)) - 1.0;
}

// Whether two sides give slopes that differ by more than `error`. One that is no number on
// either says nothing.
bool differ(const std::vector<double> &a, const std::vector<double> &b,
            const std::vector<double> &error) {
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!(std::fabs(a[i] - b[i]) <= (error.empty() ? 0.0 : error[i])) &&
            !(std::isnan(a[i]) && std::isnan(b[i])))
            return true;
    return false;
}

// Whether a sum `v` is 0 to the part `part` of its terms, whose size is `terms`.
bool none(double v, double terms, double part) {
    return std::fabs(v) <= std::max(part * terms, kNothing);
}

// Whether `call` moves neither u nor v, to the part `part` of the terms whose sizes are those of
// `terms`.
bool still(const DualHypots::Call &call, const DualHypots::Call &terms, double part) {
    return none(call.du, terms.du, part) && none(call.dv, terms.dv, part);
}

} // namespace

HypotCorners::HypotCorners(NetworkModel &model) : model_(model) {
    const auto &functions = model.functions();
    const auto it = std::find_if(functions.begin(), functions.end(),
                                 [](const Function &fn) { return calls_hypot(fn.expression); });
    if (it != functions.end())
        caller_ = static_cast<int>(it - functions.begin());
}

HypotCorners::Calls HypotCorners::calls(double t, const double *x,
                                        const NetworkModel::DualAlong &along,
                                        std::vector<double> *f, std::vector<double> *scale) {
    DualHypots kept;
    if (!model_.dual_rhs_along(t, x, along, kept, f, scale)) {
        const std::string why = model_.dual_unsupported_reason();
        throw SensitivityUnsupported(
            "Forward sensitivity: function '" +
            model_.functions()[static_cast<std::size_t>(caller_)].name +
            "' calls hypot(u, v), which has no derivative where u and v are both 0, and bngsim "
            "cannot tell whether the state rests there: " +
            (why.empty() ? "its exact derivatives do not follow the model's rates" : why) +
            ". Run without sensitivities, or write the law without hypot.");
    }
    return std::move(kept.calls);
}

// The terms themselves may cancel, as in u = X - Y. So their size is the largest of a few sums
// with weights of their own: two species whose weights are close in one have others in the next.
HypotCorners::Calls HypotCorners::sizes(double t, const double *x, const double *dx,
                                        int param_idx0) {
    std::vector<double> weighted(static_cast<std::size_t>(model_.n_species()));
    Calls out;
    for (const double irrational : {std::sqrt(2.0), std::sqrt(3.0), std::sqrt(5.0), std::sqrt(7.0)}) {
        for (std::size_t i = 0; i < weighted.size(); ++i)
            weighted[i] = weight(irrational, i) * dx[i];
        const Calls sums = calls(t, x, {weighted.data(), param_idx0});
        out.resize(sums.size());
        for (std::size_t c = 0; c < sums.size(); ++c) {
            out[c].du = std::max(out[c].du, std::fabs(sums[c].du));
            out[c].dv = std::max(out[c].dv, std::fabs(sums[c].dv));
        }
    }
    return out;
}

std::vector<double> HypotCorners::slopes(double t, const double *x,
                                         const NetworkModel::DualAlong &along, std::size_t k,
                                         int side) {
    DualHypots kept;
    kept.side.assign(k + 1, 0);
    kept.side[k] = side;
    std::vector<double> df;
    model_.dual_rhs_along(t, x, along, kept, nullptr, nullptr, &df);
    return df;
}

HypotCorners::Found HypotCorners::of_a_run(double t, const double *x,
                                           const std::vector<Column> &columns, double rtol) {
    std::vector<double> f;
    std::vector<double> scale;
    const Calls at = calls(t, x, {}, &f, &scale);
    std::vector<std::size_t> on;
    for (std::size_t k = 0; k < at.size(); ++k)
        if (none(at[k].u, 0.0, 0.0) && none(at[k].v, 0.0, 0.0))
            on.push_back(k);
    if (on.empty())
        return {};
    // Those the flow moves are passed through, on the corner for no time.
    const Calls going = calls(t, x, {f.data(), -1, 1.0});
    const Calls terms = sizes(t, x, scale.data(), -1);
    const auto passes = [&](std::size_t k) {
        return !still(going[k], terms[k], held::kHeldOnToRounding);
    };
    on.erase(std::remove_if(on.begin(), on.end(), passes), on.end());
    // A part, so less than 1 at any tolerance.
    const double error = kColumnStillTolerances * rtol;
    return columns_off(t, x, on, columns, std::max(kColumnStill, error / (1.0 + error)));
}

HypotCorners::Found HypotCorners::of_a_steady_state(const double *x,
                                                    const std::vector<Column> &columns) {
    const Calls at = calls(0.0, x, {});
    const Calls terms = sizes(0.0, x, x, -1);
    std::vector<std::size_t> on;
    for (std::size_t k = 0; k < at.size(); ++k)
        if (none(at[k].u, terms[k].du, held::kHeldOnToRounding) &&
            none(at[k].v, terms[k].dv, held::kHeldOnToRounding))
            on.push_back(k);
    return columns_off(0.0, x, on, columns, kColumnStill);
}

HypotCorners::Found HypotCorners::columns_off(double t, const double *x,
                                              const std::vector<std::size_t> &on,
                                              const std::vector<Column> &columns, double part) {
    Found found;
    for (std::size_t j = 0; j < columns.size() && !on.empty(); ++j) {
        const NetworkModel::DualAlong along{columns[j].dx, columns[j].param_idx0};
        const Calls moved = calls(t, x, along);
        const Calls terms = sizes(t, x, columns[j].dx, columns[j].param_idx0);
        const auto has_a_corner = [&](std::size_t k) {
            return !still(moved[k], terms[k], part) &&
                   differ(slopes(t, x, along, k, 1), slopes(t, x, along, k, -1),
                          columns[j].error);
        };
        const auto k = std::find_if(on.begin(), on.end(), has_a_corner);
        if (k == on.end())
            continue;
        found.columns.push_back(static_cast<int>(j));
        if (found.function < 0)
            found.function = moved[*k].function;
    }
    return found;
}

std::string HypotCorners::name(const Found &found) const {
    return "hypot(u, v) in function '" +
           model_.functions()[static_cast<std::size_t>(found.function)].name +
           "', where u and v are both 0";
}

} // namespace bngsim
