#pragma once

#include <optional>
#include <stdexcept>
#include <string>

namespace bngsim {

// A run bngsim refuses by name because the model cannot supply what an option
// asks for: force_sparse_linear_solver on a model with no sparse Jacobian to hand
// KLU (issue #1313). Distinct from std::runtime_error so the pybind11 layer maps
// it to `bngsim.SparseJacobianUnavailableError`, a SimulationError of its own: a
// caller tells the refusal from a solver failure by its type, not its text.
class SparseJacobianUnavailable : public std::runtime_error {
  public:
    explicit SparseJacobianUnavailable(const std::string &what) : std::runtime_error(what) {}
};

// An ODE run over a span CVODE cannot step through (issue #1838): a grid whose
// output times cannot be finite, refused before it starts, or a run where
// CVODE's step, or its clock (t + h), passes the largest double, ended there.
// Only the ODE engine refuses it, so the engine does, not the checks of a span
// that Python makes for every method. A std::invalid_argument, which the
// pybind11 layer maps to `bngsim.UsageError` with the code
// usage.span_out_of_reach: a ValueError, as before it had a type, and a
// BngsimError with a code, as the refusals of a span Python raises are.
class TimeSpanOutOfReach : public std::invalid_argument {
  public:
    explicit TimeSpanOutOfReach(const std::string &what) : std::invalid_argument(what) {}
};

// A traversal limit (NFsim's -utl) below the one NFsim's command line sets for
// the model, or any where NFsim looks at whole complexes: past the limit, the
// matches a firing changes are left out of date, and the counts come out wrong
// with no error. Thrown where NFsim loads the model, so no run starts under one.
// A std::invalid_argument, which the pybind11 layer maps to `bngsim.UsageError`
// with the code usage.invalid_argument and the two limits as details.
class TraversalLimitRefused : public std::invalid_argument {
  public:
    TraversalLimitRefused(const std::string &what, int limit, std::optional<int> automatic)
        : std::invalid_argument(what), limit_(limit), automatic_(automatic) {}
    int limit() const { return limit_; }
    /// NFsim's own limit for the model; std::nullopt where it sets none.
    std::optional<int> automatic_limit() const { return automatic_; }

  private:
    int limit_;
    std::optional<int> automatic_;
};

} // namespace bngsim
