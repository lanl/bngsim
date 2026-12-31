// The corner of hypot(u, v), which is where u and v are both 0 (issue #2538).
//
// There hypot is |ε|·√(u'² + v'²) along any direction that moves u or v: a slope for
// ε > 0 and the opposite one for ε < 0. No matrix times the direction gives that, so the
// partials bngsim writes for hypot read 0 at the corner (_guarded_hypot in _jacobian.py).
// That is right for a state that leaves the corner at once, which is on it for no time.
// A state that stays there has a sensitivity column that is wrong for as long as the
// column moves u or v, and is owed a refusal (contract G9, D12).
//
// hypot is √(u² + v²) as ExprTk computes it, whose squares are 0 from 1e-162 down. A species
// that runs out gets there in a long run, and the partials read 0 on it from then on. That is
// the corner too.
#pragma once

#include "bngsim/model.hpp"

#include <string>
#include <vector>

namespace bngsim {

class HypotCorners {
  public:
    explicit HypotCorners(NetworkModel &model);

    // Whether a function of the model calls hypot. Where none does, nothing below is asked.
    bool any() const { return caller_ >= 0; }

    // A sensitivity column: how the state moves with it, and its parameter, or -1. Where the
    // rates' two slopes along it differ by no more than `error`, for each species, they are the
    // same. Empty is 0.
    struct Column {
        const double *dx;
        int param_idx0;
        std::vector<double> error;
    };
    // What the state at (t, x) is told of: the columns that take it off a corner and have
    // no derivative there, and the function whose call has the corner.
    struct Found {
        std::vector<int> columns;
        int function = -1;
    };
    // Of a state a run has come to. It is on a corner where the partials read 0, and stays
    // where its flow does not move u or v. One that settles beside a corner, a rounding off it,
    // is on one side of it, and its columns are that side's.
    Found of_a_run(double t, const double *x, const std::vector<Column> &columns, double rtol);
    // Of a steady state, which is on a corner where u and v are 0 to rounding, or as small as in a
    // run.
    Found of_a_steady_state(const double *x, const std::vector<Column> &columns);

    // "hypot(u, v) in function 'rate', where u and v are both 0", of `found`.
    std::string name(const Found &found) const;

  private:
    using Calls = std::vector<DualHypots::Call>;
    // The calls along a direction; throws SensitivityUnsupported where they cannot be told.
    Calls calls(double t, const double *x, const NetworkModel::DualAlong &along,
                std::vector<double> *f = nullptr, std::vector<double> *scale = nullptr,
                std::vector<int> sides = {});
    // How large the terms are that each call's du and dv are the sums of, along `dx`.
    Calls sizes(double t, const double *x, const double *dx, int param_idx0);
    // The slopes of the rates along `along` with each call on its side of its corner: 1 for a
    // move along it, -1 for one against it, and 0 for on the corner.
    std::vector<double> slopes(double t, const double *x, const NetworkModel::DualAlong &along,
                               std::vector<int> sides);
    // For each call, 1 where it is one of those `on` their corners and `along` moves its u or v
    // by more than the part `part` of `terms`, and 0 elsewhere.
    std::vector<int> moved(double t, const double *x, const NetworkModel::DualAlong &along,
                           const std::vector<std::size_t> &on, const Calls &terms, double part);
    // Of the calls `on` their corners, the columns that take the state off one.
    Found columns_off(double t, const double *x, const std::vector<std::size_t> &on,
                      const std::vector<Column> &columns, double part);

    NetworkModel &model_;
    int caller_ = -1; // the first function that calls hypot
};

} // namespace bngsim
