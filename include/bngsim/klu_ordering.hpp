// bngsim/include/bngsim/klu_ordering.hpp — the ordering KLU factors the Newton
// matrix in (issue #2176)
//
// SUNLinSol_KLU leaves KLU on SUNDIALS' default ordering, COLAMD
// (SUNKLU_ORDERING_DEFAULT in sunlinsol_klu.h), not on KLU's own default, AMD
// (klu_defaults). On rule-derived networks COLAMD's factor of I - gamma*J holds
// several times the entries of AMD's: 0.28 of n^2 against 0.052 on a network of
// 1,612 species, and 0.56 against 0.051 on one of 2,709. Runs of those two spent
// 92% and 96% of their time in klu_l_refactor, and took 15 and 65 times as long
// as with AMD, in about as many steps. On the KLU-routed networks of 149 to
// 3,744 species in benchmarks/_dev/suite_ode.json, AMD took 0.20 to 0.85 of
// COLAMD's time. So every KLU solver bngsim makes orders with AMD: the run's
// (setup_linsol_and_jac), the one the look inside a step factors with
// (changes_inside), and the steady-state march's.
//
// AMD is not the better order everywhere: on prion_aggregation (104 species,
// routed to the dense LU) COLAMD finds a nearly triangular one and AMD's factor
// is close to dense. BNGSIM_KLU_ORDERING picks the ordering instead: "amd" (the
// default), "colamd" (SUNDIALS' default, what bngsim used before) or "natural"
// (none), in any case. Any other value is an error. It is read when a KLU solver
// is made, so set it before the Simulator is made: a Simulator keeps its solver,
// and the solver's symbolic analysis, from one run to the next.
//
// A caller that makes several solvers in one process picks the ordering for
// each: SolverOptions::klu_ordering and SteadyStateOptions::klu_ordering take
// the same three names, and an empty one leaves the choice to the variable
// (issue #2306). A timing that interleaves orderings on one model cannot set a
// variable the whole process reads.
//
// The LU-fill estimate the routing reads (compute_lu_fill_estimate in
// model_builder.cpp) analyzes with AMD whatever this says.

#pragma once

#ifdef BNGSIM_HAS_KLU

#include <sundials/sundials_errors.h>
#include <sunlinsol/sunlinsol_klu.h>

#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace bngsim {

// SUNDIALS' code for the ordering `name` is, in any case: 0 AMD, 1 COLAMD,
// 2 natural. Any other name is an error that says where it was given (`what`:
// "BNGSIM_KLU_ORDERING=" for the variable, "klu_ordering=" for an option).
inline int klu_ordering_code(const std::string &name, const char *what) {
    std::string s(name);
    for (char &c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (s == "amd") {
        return 0;
    }
    if (s == "colamd") {
        return 1;
    }
    if (s == "natural") {
        return 2;
    }
    throw std::invalid_argument(std::string(what) + name +
                                ": expected amd (the default), colamd or natural");
}

// SUNDIALS' code for the ordering a solver is made with: the one `chosen`
// names (an option's klu_ordering) or, where that is empty, the one
// BNGSIM_KLU_ORDERING names, AMD when it is unset or empty too. The variable
// is read fresh at each call, and not at all where `chosen` names one.
inline int klu_ordering(const std::string &chosen = std::string()) {
    if (!chosen.empty()) {
        return klu_ordering_code(chosen, "klu_ordering=");
    }
    const char *v = std::getenv("BNGSIM_KLU_ORDERING");
    if (v == nullptr || *v == '\0') {
        return 0;
    }
    return klu_ordering_code(v, "BNGSIM_KLU_ORDERING=");
}

// klu_ordering(chosen) for a report, which must not fail a solve that is done:
// -1 where the name is none of the three.
inline int klu_ordering_or_none(const std::string &chosen = std::string()) {
    try {
        return klu_ordering(chosen);
    } catch (const std::invalid_argument &) {
        return -1;
    }
}

// The name of an ordering's code, as the options and the variable take it.
inline const char *klu_ordering_name(int code) {
    return code == 1 ? "colamd" : code == 2 ? "natural" : "amd";
}

// Set a KLU solver's ordering to klu_ordering(chosen), before its first setup
// analyzes the matrix. Returns the code it set.
inline int set_klu_ordering(SUNLinearSolver LS, const std::string &chosen = std::string()) {
    const int code = klu_ordering(chosen);
    if (SUNLinSol_KLUSetOrdering(LS, code) != SUN_SUCCESS) {
        throw std::runtime_error("SUNLinSol_KLUSetOrdering failed");
    }
    return code;
}

} // namespace bngsim

#endif // BNGSIM_HAS_KLU
