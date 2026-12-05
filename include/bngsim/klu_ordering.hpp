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

// SUNDIALS' code for the ordering BNGSIM_KLU_ORDERING names: 0 AMD (also when
// it is unset or empty), 1 COLAMD, 2 natural. Read fresh at each call.
inline int klu_ordering() {
    const char *v = std::getenv("BNGSIM_KLU_ORDERING");
    if (v == nullptr || *v == '\0') {
        return 0;
    }
    std::string s(v);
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
    throw std::invalid_argument("BNGSIM_KLU_ORDERING=" + std::string(v) +
                                ": expected amd (the default), colamd or natural");
}

// Set a KLU solver's ordering to klu_ordering(), before its first setup
// analyzes the matrix.
inline void set_klu_ordering(SUNLinearSolver LS) {
    if (SUNLinSol_KLUSetOrdering(LS, klu_ordering()) != SUN_SUCCESS) {
        throw std::runtime_error("SUNLinSol_KLUSetOrdering failed");
    }
}

} // namespace bngsim

#endif // BNGSIM_HAS_KLU
