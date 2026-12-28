// bngsim/tests/test_bngsim.cpp — Unit tests for bngsim Phase A
//
// Simple test driver (no external test framework for Phase A).
// Each test function returns 0 on success, 1 on failure.

#include <bngsim/bngsim.hpp>
#include <bngsim/bngsim_api.h>
#include <bngsim/mm_jacobian.hpp> // test_mm_tqssa_stiff_root calls mm_tqssa directly

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <pthread.h>
#endif

// Test data directory (set by CMake)
#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "data"
#endif

static int tests_run = 0;
static int tests_passed = 0;

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::cerr << "  FAIL: " << msg << " [" << __FILE__ << ":"       \
                      << __LINE__ << "]" << std::endl;                      \
            return 1;                                                       \
        }                                                                   \
    } while (0)

#define CHECK_CLOSE(a, b, tol, msg)                                         \
    do {                                                                    \
        double _a = (a), _b = (b), _tol = (tol);                           \
        if (std::abs(_a - _b) > _tol) {                                     \
            std::cerr << "  FAIL: " << msg << " — expected " << _b          \
                      << ", got " << _a << " (tol=" << _tol << ")"          \
                      << " [" << __FILE__ << ":" << __LINE__ << "]"         \
                      << std::endl;                                         \
            return 1;                                                       \
        }                                                                   \
    } while (0)

#define RUN_TEST(func)                                                      \
    do {                                                                    \
        ++tests_run;                                                        \
        std::cout << "  " << #func << "... " << std::flush;                 \
        int _rc = func();                                                   \
        if (_rc == 0) {                                                     \
            ++tests_passed;                                                 \
            std::cout << "OK" << std::endl;                                 \
        } else {                                                            \
            std::cout << "FAILED" << std::endl;                             \
        }                                                                   \
    } while (0)

static std::string data_path(const std::string& filename) {
    return std::string(TEST_DATA_DIR) + "/" + filename;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: Load a .net file and check model dimensions
// ═══════════════════════════════════════════════════════════════════════════════

int test_load_simple_decay() {
    auto model = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));

    CHECK(model.n_species() == 2, "Expected 2 species");
    CHECK(model.n_reactions() == 1, "Expected 1 reaction");
    CHECK(model.n_observables() == 2, "Expected 2 observables");
    CHECK(model.n_parameters() == 1, "Expected 1 parameter");

    CHECK_CLOSE(model.get_param("k1"), 0.1, 1e-15, "k1 value");
    CHECK(model.species()[0].name == "A()", "Species 0 name");
    CHECK(model.species()[1].name == "B()", "Species 1 name");
    CHECK_CLOSE(model.species()[0].concentration, 100.0, 1e-15, "A(0)");
    CHECK_CLOSE(model.species()[1].concentration, 0.0, 1e-15, "B(0)");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: ODE simulation of first-order decay (analytical solution)
// ═══════════════════════════════════════════════════════════════════════════════

int test_ode_simple_decay() {
    auto model = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));
    bngsim::CvodeSimulator sim(model);

    bngsim::TimeSpec times;
    times.t_start = 0.0;
    times.t_end = 50.0;
    times.n_points = 51;

    auto result = sim.run(times);

    CHECK(result.n_times() == 51, "Expected 51 time points");
    CHECK(result.n_species() == 2, "Expected 2 species in result");
    CHECK(result.n_observables() == 2, "Expected 2 observables in result");

    // Check against analytical solution: A(t) = 100*exp(-0.1*t)
    const auto& time = result.time();
    const auto& species = result.species_data();

    for (int i = 0; i < result.n_times(); ++i) {
        double t = time[i];
        double A_exact = 100.0 * std::exp(-0.1 * t);
        double B_exact = 100.0 - A_exact;
        double A_sim = species[i * 2 + 0];
        double B_sim = species[i * 2 + 1];

        CHECK_CLOSE(A_sim, A_exact, 1e-4,
                    "A(" + std::to_string(t) + ")");
        CHECK_CLOSE(B_sim, B_exact, 1e-4,
                    "B(" + std::to_string(t) + ")");
    }

    // Check solver stats are populated
    CHECK(result.solver_stats().n_steps > 0, "Solver took some steps");
    CHECK(result.solver_stats().n_rhs_evals > 0, "Some RHS evals");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: Parameter update and re-simulation
// ═══════════════════════════════════════════════════════════════════════════════

int test_param_update() {
    auto model = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));

    // Change k1 from 0.1 to 1.0
    model.set_param("k1", 1.0);
    CHECK_CLOSE(model.get_param("k1"), 1.0, 1e-15, "k1 after set");

    bngsim::CvodeSimulator sim(model);
    bngsim::TimeSpec times{0.0, 5.0, 51};
    auto result = sim.run(times);

    // A(5) = 100*exp(-1.0*5) ≈ 0.674
    double A_end = result.species_data()[(result.n_times() - 1) * 2 + 0];
    CHECK_CLOSE(A_end, 100.0 * std::exp(-5.0), 1e-3, "A(5) with k1=1.0");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: Model reset restores initial conditions
// ═══════════════════════════════════════════════════════════════════════════════

int test_reset() {
    auto model = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));

    // Simulate to change species concentrations
    bngsim::CvodeSimulator sim(model);
    bngsim::TimeSpec times{0.0, 10.0, 11};
    sim.run(times);

    // Reset and check initial conditions restored
    model.reset();
    CHECK_CLOSE(model.species()[0].concentration, 100.0, 1e-15, "A after reset");
    CHECK_CLOSE(model.species()[1].concentration, 0.0, 1e-15, "B after reset");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: Reversible binding reaches equilibrium
// ═══════════════════════════════════════════════════════════════════════════════

int test_ode_reversible() {
    auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
    bngsim::CvodeSimulator sim(model);

    bngsim::TimeSpec times{0.0, 1000.0, 101};
    auto result = sim.run(times);

    // At equilibrium: kf*A*B = kr*C, and A + C = 100, B + C = 50
    // So C_eq satisfies: kf*(100-C)*(50-C) = kr*C
    // 0.001*(100-C)*(50-C) = 0.1*C
    // This is a quadratic — at equilibrium C should be around 3.1
    int last = result.n_times() - 1;
    double C_eq = result.species_data()[last * 3 + 2];

    CHECK(C_eq > 2.0, "C_eq should be > 2");
    CHECK(C_eq < 50.0, "C_eq should be < 50");

    // Conservation: A + C = 100
    double A_eq = result.species_data()[last * 3 + 0];
    CHECK_CLOSE(A_eq + C_eq, 100.0, 1e-3, "Conservation A + C = 100");

    // Conservation: B + C = 50
    double B_eq = result.species_data()[last * 3 + 1];
    CHECK_CLOSE(B_eq + C_eq, 50.0, 1e-3, "Conservation B + C = 50");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: steady_state early-stop truncates the Result (issue #47)
// ═══════════════════════════════════════════════════════════════════════════════

int test_ode_steady_state_early_stop() {
    // Baseline: full run, no early stop.
    auto full_model = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));
    bngsim::CvodeSimulator full_sim(full_model);
    bngsim::TimeSpec times{0.0, 200.0, 21};
    auto full = full_sim.run(times);
    CHECK(full.n_times() == 21, "Full run keeps all 21 rows");
    CHECK(!full.solver_stats().steady_state_reached, "Full run did not flag steady state");

    // Early-stop run with a loose tolerance: ||f||/n crosses 1e-4 at t=120,
    // so the Result is truncated to the first 13 rows (t = 0..120).
    auto ss_model = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));
    bngsim::CvodeSimulator ss_sim(ss_model);
    bngsim::SolverOptions opts;
    opts.steady_state = true;
    opts.steady_state_tol = 1e-4;
    auto ss = ss_sim.run(times, opts);

    CHECK(ss.solver_stats().steady_state_reached, "Early-stop flagged steady state");
    CHECK(ss.n_times() < 21, "Early-stop truncated the Result");
    CHECK_CLOSE(ss.time().back(), 120.0, 1e-9, "Early-stop final time is t=120");
    CHECK(static_cast<int>(ss.time().size()) == ss.n_times(), "time() length matches n_times");
    CHECK(static_cast<int>(ss.species_data().size()) == ss.n_times() * ss.n_species(),
          "species_data length matches truncated n_times");

    // Truncated rows must equal the same rows of the full run (early-stop only
    // drops trailing rows; it does not perturb the kept ones).
    for (int i = 0; i < ss.n_times(); ++i) {
        CHECK_CLOSE(ss.time()[i], full.time()[i], 1e-12, "time row matches full run");
        for (int s = 0; s < ss.n_species(); ++s) {
            CHECK_CLOSE(ss.species_data()[i * ss.n_species() + s],
                        full.species_data()[i * full.n_species() + s], 1e-12,
                        "species row matches full run");
        }
    }

    // Tolerance too tight to reach within the window → no truncation.
    auto no_ss_model = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));
    bngsim::CvodeSimulator no_ss_sim(no_ss_model);
    bngsim::SolverOptions tight;
    tight.steady_state = true;
    tight.steady_state_tol = 1e-14;
    auto no_ss = no_ss_sim.run(times, tight);
    CHECK(!no_ss.solver_stats().steady_state_reached, "Tight tol does not reach steady state");
    CHECK(no_ss.n_times() == 21, "Tight tol keeps all rows");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: find_steady_state method routing — default integration, kinsol alias
// for newton, integration parity criterion, invalid method (ss_method plan)
// ═══════════════════════════════════════════════════════════════════════════════

int test_find_steady_state_methods() {
    // Default method is "integration" (CVODE parity early-stop only, no KINSOL
    // polish; GH #28 measured the polish as a 1.4-3.9x net cost). On a
    // reversible A<->B model it converges and reports "integration".
    {
        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        bngsim::SteadyStateOptions opts; // method defaults to "integration"
        CHECK(opts.method == "integration", "Default steady-state method is integration");
        auto ss = bngsim::find_steady_state(model, opts);
        CHECK(ss.converged, "Default integration converges on reversible model");
        CHECK(ss.method_used == "integration", "Default reports method_used=integration");
        CHECK(ss.residual < opts.tol, "Default residual below tol (||f||_2/n)");
    }

    // "kinsol" is an input alias for "newton"; the canonical name is echoed.
    {
        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        bngsim::SteadyStateOptions opts;
        opts.method = "kinsol";
        auto ss = bngsim::find_steady_state(model, opts);
        CHECK(ss.converged, "kinsol alias converges");
        CHECK(ss.method_used == "newton", "kinsol alias echoes canonical newton");
    }

    // "integration" uses the BNG2.pl parity early-stop (||f||_2/n < tol) and
    // agrees with Newton on the equilibrium concentrations.
    {
        auto m_int = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        bngsim::SteadyStateOptions int_opts;
        int_opts.method = "integration";
        int_opts.tol = 1e-8;
        auto ss_int = bngsim::find_steady_state(m_int, int_opts);
        CHECK(ss_int.converged, "integration converges on reversible model");
        CHECK(ss_int.method_used == "integration", "integration reports method_used=integration");
        CHECK(ss_int.residual < int_opts.tol, "integration residual below tol (||f||_2/n)");

        auto m_new = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        bngsim::SteadyStateOptions new_opts;
        new_opts.method = "newton";
        auto ss_new = bngsim::find_steady_state(m_new, new_opts);
        for (size_t i = 0; i < ss_int.concentrations.size(); ++i) {
            CHECK_CLOSE(ss_int.concentrations[i], ss_new.concentrations[i], 1e-4,
                        "integration and newton agree on equilibrium");
        }
    }

    // Removed "auto" (and any other unknown method) is rejected.
    {
        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        bngsim::SteadyStateOptions opts;
        opts.method = "auto";
        bool threw = false;
        try {
            bngsim::find_steady_state(model, opts);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "method=auto is rejected (removed)");
    }

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: steady_state_mask — solving f(y) = 0 on a subspace (issue #74)
//
// pure_sink_conserved.net is $S -> A -> Ad with a conserved binder (B + AB =
// Btot). Ad is a write-only accumulator: dAd/dt = kdeg*A* = ksyn = 2 forever, so
// ||f||_2/n has a floor at sqrt(4)/5 = 0.4 and the unmasked solve cannot
// converge however long it integrates. Every number checked here is closed form
// (derived in the .net header), not the solver's own answer.
// ═══════════════════════════════════════════════════════════════════════════════

int test_steady_state_mask_pure_sink() {
    const double ksyn = 2.0, kon = 3.0, koff = 1.0, kdeg = 0.5, btot = 10.0;
    const double a_ss = ksyn / kdeg;
    const double den = koff + kon * a_ss;
    const double b_ss = btot * koff / den;
    const double ab_ss = btot * kon * a_ss / den;

    // Structural detection: exactly Ad (index 4). Not $S (fixed), not B/AB
    // (consumed by the unbinding reaction), not A (consumed by binding).
    {
        auto model = bngsim::NetworkModel::from_net(data_path("pure_sink_conserved.net"));
        const auto sinks = model.pure_sink_species();
        CHECK(sinks.size() == 1, "pure_sink_species finds exactly one accumulator");
        CHECK(sinks[0] == 4, "the accumulator is Ad (index 4)");
        CHECK(model.species_names()[sinks[0]] == "Ad()", "and it is named Ad()");
    }

    // Unmasked: fails at the structural floor, and says which species did it.
    {
        auto model = bngsim::NetworkModel::from_net(data_path("pure_sink_conserved.net"));
        bngsim::SteadyStateOptions opts;
        opts.max_time = 1e4;
        auto ss = bngsim::find_steady_state(model, opts);
        CHECK(!ss.converged, "unmasked solve does not converge past a pure sink");
        CHECK_CLOSE(ss.residual, ksyn / 5.0, 1e-6, "residual sits at the ||f||/n floor");
        CHECK(ss.n_residual_species == 5, "unmasked norm covers every species");
        CHECK(ss.excluded_species.empty(), "unmasked excludes nothing");
        CHECK(ss.unconverged_pure_sinks.size() == 1, "the failure names one accumulator");
        CHECK(ss.unconverged_pure_sinks[0] == "Ad()", "and names it Ad()");
    }

    // Masked: converges to the closed-form root on BOTH methods. The KINSOL
    // unknown set is `independent ∩ included`; getting that intersection wrong
    // still yields a self-consistent (and wrong) answer, so this is checked
    // against algebra rather than against the other method alone.
    for (const std::string method : {std::string("integration"), std::string("newton")}) {
        auto model = bngsim::NetworkModel::from_net(data_path("pure_sink_conserved.net"));
        bngsim::SteadyStateOptions opts;
        opts.method = method;
        opts.steady_state_mask = {1, 1, 1, 1, 0};
        auto ss = bngsim::find_steady_state(model, opts);
        CHECK(ss.converged, "masked solve converges");
        CHECK(ss.n_residual_species == 4, "masked norm covers four species");
        CHECK(ss.excluded_species.size() == 1 && ss.excluded_species[0] == 4,
              "masked result reports the excluded index");
        CHECK(ss.unconverged_pure_sinks.empty(), "a converged solve reports no sink");
        CHECK_CLOSE(ss.concentrations[1], a_ss, 1e-6, "A* = ksyn/kdeg");
        CHECK_CLOSE(ss.concentrations[2], b_ss, 1e-6, "B* = Btot*koff/(koff+kon*A*)");
        CHECK_CLOSE(ss.concentrations[3], ab_ss, 1e-6, "AB* = Btot*kon*A*/(koff+kon*A*)");
        CHECK_CLOSE(ss.concentrations[2] + ss.concentrations[3], btot, 1e-6,
                    "the conserved moiety survives the reduced solve");
        CHECK(ss.concentrations[4] > 0.0, "the excluded species still integrated");
    }

    // An all-true mask must mean exactly what no mask means — it is routed back
    // onto the unmasked path rather than through the restricted one, which drops
    // $-fixed species from the unknown set and so is NOT identical.
    {
        auto m0 = bngsim::NetworkModel::from_net(data_path("pure_sink_conserved.net"));
        bngsim::SteadyStateOptions o0;
        o0.max_time = 1e4;
        auto plain = bngsim::find_steady_state(m0, o0);

        auto m1 = bngsim::NetworkModel::from_net(data_path("pure_sink_conserved.net"));
        bngsim::SteadyStateOptions o1;
        o1.max_time = 1e4;
        o1.steady_state_mask = {1, 1, 1, 1, 1};
        auto all_true = bngsim::find_steady_state(m1, o1);

        CHECK(plain.converged == all_true.converged, "all-true mask: same verdict");
        CHECK(plain.residual == all_true.residual, "all-true mask: identical residual");
        CHECK(plain.method_used == all_true.method_used, "all-true mask: same path");
        CHECK(all_true.excluded_species.empty(), "all-true mask excludes nothing");
        for (size_t i = 0; i < plain.concentrations.size(); ++i) {
            CHECK(plain.concentrations[i] == all_true.concentrations[i],
                  "all-true mask: bit-identical state");
        }
    }

    // A wrong-length mask is an error, not a solve that tested other species.
    {
        auto model = bngsim::NetworkModel::from_net(data_path("pure_sink_conserved.net"));
        bngsim::SteadyStateOptions opts;
        opts.steady_state_mask = {1, 1};
        bool threw = false;
        try {
            bngsim::find_steady_state(model, opts);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "a mask of the wrong length is rejected");
    }

    // An empty subspace has no f(y) = 0 to solve.
    {
        auto model = bngsim::NetworkModel::from_net(data_path("pure_sink_conserved.net"));
        bngsim::SteadyStateOptions opts;
        opts.steady_state_mask = {0, 0, 0, 0, 0};
        bool threw = false;
        try {
            bngsim::find_steady_state(model, opts);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "an all-false mask is rejected");
    }

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: both steady-state tiers factor the model's Jacobian (issue #127)
//
// Before #127 neither did: the march never called CVodeSetJacFn and the polish
// never called KINSetJacFn, so each Jacobian setup differenced the RHS at one
// evaluation per unknown — on models whose closed form was already assembled.
// `jacobian="fd"` still selects exactly that, which is what makes the two halves
// of this test an A/B on one binary.
//
// The reduced polish is the part worth checking against algebra rather than
// against itself: KINSOL's difference quotient differentiates the REDUCED
// residual and so gets the conservation-law projection for free, while a
// closed-form fill is of the full ns×ns system and has to be projected by hand
// (ss_reduce_jacobian). A projection that did not match would be a Newton matrix
// for a different system.
// ═══════════════════════════════════════════════════════════════════════════════

int test_steady_state_solver_jacobian() {
    // What ran is reported, and "fd" still picks the difference quotient.
    {
        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        CHECK(model.analytical_jacobian_complete(), "fixture has a closed-form Jacobian");

        bngsim::SteadyStateOptions opts; // jacobian defaults to "auto"
        auto ss_auto = bngsim::find_steady_state(model, opts);
        CHECK(ss_auto.converged, "auto converges");
        CHECK(ss_auto.solver_jacobian_source == "analytical",
              "auto factors the interpreted closed form");
        CHECK(!ss_auto.solver_jacobian_retried, "and did not have to call it off");

        auto m_fd = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        bngsim::SteadyStateOptions fd_opts;
        fd_opts.jacobian = "fd";
        auto ss_fd = bngsim::find_steady_state(m_fd, fd_opts);
        CHECK(ss_fd.converged, "fd converges");
        CHECK(ss_fd.solver_jacobian_source == "finite-difference",
              "fd still differences, in both tiers");
        for (size_t i = 0; i < ss_auto.concentrations.size(); ++i) {
            CHECK_CLOSE(ss_auto.concentrations[i], ss_fd.concentrations[i], 1e-6,
                        "the Jacobian source does not move the root");
        }
    }

    // The difference-quotient columns are gone: same march, fewer RHS calls.
    // Counted at the MODEL, which sees CVODE's DQ columns as ordinary
    // evaluations; the marches are the same trajectory to the same criterion, so
    // what separates the counts is the Jacobian and nothing else.
    {
        std::uint64_t evals[2] = {0, 0};
        const std::string strategies[2] = {"fd", "auto"};
        for (int k = 0; k < 2; ++k) {
            auto model = bngsim::NetworkModel::from_net(data_path("pure_sink_conserved.net"));
            bngsim::SteadyStateOptions opts;
            opts.jacobian = strategies[k];
            opts.steady_state_mask = {1, 1, 1, 1, 0};
            model.reset_rhs_counters();
            auto ss = bngsim::find_steady_state(model, opts);
            CHECK(ss.converged, "masked solve converges under both strategies");
            evals[k] = model.rhs_eval_count();
        }
        CHECK(evals[1] < evals[0], "the closed form removes RHS evaluations from the march");
    }

    // The reduced (conservation-law) polish, against the closed-form root the
    // issue #74 test derives from the .net header — the same algebra, now asked
    // of the projected Jacobian.
    {
        const double ksyn = 2.0, kon = 3.0, koff = 1.0, kdeg = 0.5, btot = 10.0;
        const double a_ss = ksyn / kdeg;
        const double den = koff + kon * a_ss;
        for (const std::string strategy : {std::string("fd"), std::string("auto")}) {
            auto model = bngsim::NetworkModel::from_net(data_path("pure_sink_conserved.net"));
            bngsim::SteadyStateOptions opts;
            opts.method = "newton";
            opts.jacobian = strategy;
            opts.steady_state_mask = {1, 1, 1, 1, 0};
            auto ss = bngsim::find_steady_state(model, opts);
            CHECK(ss.converged, "reduced polish converges under both strategies");
            CHECK_CLOSE(ss.concentrations[1], a_ss, 1e-6, "A* = ksyn/kdeg");
            CHECK_CLOSE(ss.concentrations[2], btot * koff / den, 1e-6,
                        "B* = Btot*koff/(koff+kon*A*)");
            CHECK_CLOSE(ss.concentrations[3], btot * kon * a_ss / den, 1e-6,
                        "AB* = Btot*kon*A*/(koff+kon*A*)");
            CHECK_CLOSE(ss.concentrations[2] + ss.concentrations[3], btot, 1e-6,
                        "the conserved moiety survives the projected Newton");
        }
    }

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: the march routes to KLU the way run() does (issue #128)
//
// Before #128 the steady-state paths had no sparse option at all — the march
// built a SUNDenseMatrix unconditionally, so a caller who set
// force_sparse_linear_solver on the Simulator silently got a dense
// factorization, and the models run() sends to KLU paid 2.0-3.9x on wall clock
// for the same answer.
//
// The fixtures here are far below SPARSE_THRESHOLD, so the route is taken by the
// force flag rather than by size: that makes the assertions deterministic and
// keeps the property under test ("the routing does not move the answer, and the
// two Jacobian fills are the same matrix in two layouts") separate from any
// judgment about where the size/density cutoff belongs.
//
// The whole sparse half is BNGSIM_HAS_KLU-gated because it must be: the CI
// native build configures with -DBNGSIM_ENABLE_KLU=OFF, where every one of these
// solves must compile to — and produce — the pre-#128 dense behavior. That is
// the third thing the issue asked to be measured, and here it is asserted.
// ═══════════════════════════════════════════════════════════════════════════════

int test_steady_state_linear_solver_routing() {
    // Reference: the dense factorization, which is what every one of these
    // A model this small is below SPARSE_THRESHOLD, so the auto rule leaves it
    // dense with or without KLU — the flags are the only way in.
    {
        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        bngsim::SteadyStateOptions opts;
        auto ss = bngsim::find_steady_state(model, opts);
        CHECK(ss.converged, "the default solve converges");
        CHECK(ss.linear_solver == "dense" || ss.linear_solver == "lapack-dense",
              "a 2-species model stays dense under the auto rule");
    }

    // The pair is a contradiction, not a precedence question — same refusal
    // run() makes.
    {
        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        bngsim::SteadyStateOptions opts;
        opts.force_dense_linear_solver = true;
        opts.force_sparse_linear_solver = true;
        bool threw = false;
        try {
            bngsim::find_steady_state(model, opts);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "both force flags at once is rejected");
    }

#ifdef BNGSIM_HAS_KLU
    // Reference: the dense factorization, which is what every one of these
    // solves did before #128. Checked at each call site — CHECK returns from the
    // enclosing test, which a lambda cannot do for it.
    auto dense_root = [](const std::string &fixture, const std::string &jacobian) {
        auto model = bngsim::NetworkModel::from_net(data_path(fixture));
        bngsim::SteadyStateOptions opts;
        opts.jacobian = jacobian;
        opts.force_dense_linear_solver = true;
        return bngsim::find_steady_state(model, opts);
    };

    // Both Jacobian strategies over the sparse route. "auto" exercises the CSC
    // analytical fill; "fd" exercises the colored difference quotient, which on
    // this route is not an optimization but a requirement — CVODE's built-in
    // difference quotient covers dense and banded matrices only, so without a
    // callback the linear solver would fail to initialize at all.
    for (const std::string jacobian : {std::string("auto"), std::string("fd")}) {
        auto ref = dense_root("two_species_reversible.net", jacobian);
        CHECK(ref.converged, "the dense reference converges (" + jacobian + ")");
        CHECK(ref.linear_solver == "dense" || ref.linear_solver == "lapack-dense",
              "force_dense_linear_solver pins the dense solver");
        double scale = 0.0;
        for (double v : ref.concentrations)
            scale = std::max(scale, std::abs(v));

        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        bngsim::SteadyStateOptions opts;
        opts.jacobian = jacobian;
        opts.force_sparse_linear_solver = true;
        auto ss = bngsim::find_steady_state(model, opts);
        CHECK(ss.converged, "the KLU-routed march converges (" + jacobian + ")");
        CHECK(ss.linear_solver == "klu", "force_sparse_linear_solver reaches the march");
        CHECK(ss.solver_jacobian_source == ref.solver_jacobian_source,
              "the linear solver does not change which Jacobian is factored");
        // Absolute against the model's own scale, not relative per component: a
        // species that settles to ~0 makes a relative diff read 100% for a
        // difference of one ulp.
        for (size_t i = 0; i < ref.concentrations.size(); ++i) {
            CHECK_CLOSE(ss.concentrations[i], ref.concentrations[i], 1e-7 * std::max(scale, 1.0),
                        "KLU and the dense LU find the same root (" + jacobian + ")");
        }
    }

    // The polish is deliberately NOT routed: it factors the conservation-law
    // reduction, whose sparsity pattern is a different object from the model's.
    // Sending the march to KLU must therefore leave the closed-form root of the
    // reduced system exactly where issue #74's algebra puts it.
    {
        const double ksyn = 2.0, kon = 3.0, koff = 1.0, kdeg = 0.5, btot = 10.0;
        const double a_ss = ksyn / kdeg;
        const double den = koff + kon * a_ss;
        auto model = bngsim::NetworkModel::from_net(data_path("pure_sink_conserved.net"));
        bngsim::SteadyStateOptions opts;
        opts.method = "newton";
        opts.force_sparse_linear_solver = true;
        opts.steady_state_mask = {1, 1, 1, 1, 0};
        auto ss = bngsim::find_steady_state(model, opts);
        CHECK(ss.converged, "the two-tier solve converges with a KLU-routed tier 1");
        CHECK(ss.linear_solver == "klu", "and reports the march's solver");
        CHECK_CLOSE(ss.concentrations[1], a_ss, 1e-6, "A* = ksyn/kdeg");
        CHECK_CLOSE(ss.concentrations[2], btot * koff / den, 1e-6,
                    "B* = Btot*koff/(koff+kon*A*)");
        CHECK_CLOSE(ss.concentrations[3], btot * kon * a_ss / den, 1e-6,
                    "AB* = Btot*kon*A*/(koff+kon*A*)");
    }
#else
    // No KLU in this build: the flag is a no-op and everything factors densely,
    // exactly as it did before #128.
    {
        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        bngsim::SteadyStateOptions opts;
        opts.force_sparse_linear_solver = true;
        auto ss = bngsim::find_steady_state(model, opts);
        CHECK(ss.converged, "force_sparse still converges without KLU");
        CHECK(ss.linear_solver == "dense" || ss.linear_solver == "lapack-dense",
              "without KLU the sparse route does not exist and the march stays dense");
    }
#endif

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: SSA simulation produces reasonable results
// ═══════════════════════════════════════════════════════════════════════════════

int test_ssa_simple_decay() {
    auto model = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));
    bngsim::SsaSimulator sim(model);

    bngsim::TimeSpec times{0.0, 50.0, 51};
    auto result = sim.run(times, 42);

    CHECK(result.n_times() == 51, "Expected 51 time points");

    // SSA with 100 molecules: A(50) ≈ 100*exp(-5) ≈ 0.67
    // Large stochastic fluctuations expected — just check it decreased
    double A_init = result.species_data()[0 * 2 + 0];
    double A_end = result.species_data()[50 * 2 + 0];

    CHECK_CLOSE(A_init, 100.0, 1e-10, "A(0) should be 100");
    CHECK(A_end < A_init, "A should decrease over time");
    CHECK(A_end < 10.0, "A(50) should be small (< 10) with k1=0.1");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: SSA deterministic seeding produces reproducible results
// ═══════════════════════════════════════════════════════════════════════════════

int test_ssa_reproducibility() {
    auto model1 = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));
    auto model2 = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));

    bngsim::SsaSimulator sim1(model1);
    bngsim::SsaSimulator sim2(model2);

    bngsim::TimeSpec times{0.0, 10.0, 11};
    auto result1 = sim1.run(times, 12345);
    auto result2 = sim2.run(times, 12345);

    // Same seed → identical results
    for (int i = 0; i < result1.n_times(); ++i) {
        for (int j = 0; j < result1.n_species(); ++j) {
            int idx = i * result1.n_species() + j;
            CHECK_CLOSE(result1.species_data()[idx],
                        result2.species_data()[idx],
                        1e-15, "Reproducibility at t=" + std::to_string(i));
        }
    }

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: GH #616 — per-reaction firing counts and propensity integrals
// ═══════════════════════════════════════════════════════════════════════════════

int test_ssa_reaction_stats() {
    bngsim::TimeSpec times{0.0, 50.0, 51};

    // Off by default: no block, and this run is the reference trajectory.
    auto model_ref = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));
    bngsim::SsaSimulator plain(model_ref);
    auto ref = plain.run(times, 42);
    CHECK(ref.n_reaction_stats() == 0, "No reaction statistics unless asked for");
    CHECK(ref.reaction_firing_counts().empty(), "Counts block empty when off");
    CHECK(ref.reaction_labels().empty(), "No reaction labels when off");

    auto model = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));
    bngsim::SsaSimulator sim(model);
    sim.set_record_reaction_stats(true);
    auto res = sim.run(times, 42);

    // Recording changes nothing about the trajectory.
    for (int i = 0; i < ref.n_times(); ++i) {
        for (int j = 0; j < ref.n_species(); ++j) {
            int idx = i * ref.n_species() + j;
            CHECK_CLOSE(res.species_data()[idx], ref.species_data()[idx], 1e-15,
                        "Trajectory identical with statistics on, t index " + std::to_string(i));
        }
    }

    CHECK(res.n_reaction_stats() == 1, "One reaction, one column");
    CHECK(res.reaction_labels().size() == 1 && res.reaction_labels()[0] == "R1 (A() -> B())",
          "Reaction label is the .net index and the reaction in species names");
    const auto &counts = res.reaction_firing_counts();
    const auto &integrals = res.reaction_propensity_integrals();
    CHECK(counts.size() == 51 && integrals.size() == 51, "One row per output time");
    CHECK(counts[0] == 0.0 && integrals[0] == 0.0, "Nothing has happened at t_start");
    for (int i = 0; i < 51; ++i) {
        // Every fire of A -> B consumes one A, so the count is A(0) - A(t) exactly.
        double a_t = res.species_data()[i * res.n_species() + 0];
        CHECK_CLOSE(counts[i], 100.0 - a_t, 1e-12, "Count equals molecules consumed");
        if (i > 0) {
            CHECK(counts[i] >= counts[i - 1], "Counts never decrease");
            CHECK(integrals[i] >= integrals[i - 1], "Integrals never decrease");
        }
    }
    // k1 = 0.1 and A(t) <= 100 bound the integral by 0.1 * 100 * 50; it is positive
    // once anything has fired.
    CHECK(integrals[50] > 0.0 && integrals[50] <= 500.0,
          "Integrated propensity within its trivial bounds");
    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Regression: SSA rounds fractional initial molecule populations
// ═══════════════════════════════════════════════════════════════════════════════

int test_ssa_fractional_initial_population_rounds() {
    auto model = bngsim::NetworkModel::from_net(data_path("fractional_ssa.net"));
    bngsim::SsaSimulator sim(model);

    bngsim::TimeSpec times{0.0, 5.0, 6};
    auto result = sim.run(times, 1);

    CHECK_CLOSE(result.species_data()[0], 6.0, 1e-12, "SSA should record rounded A(0)");

    for (int i = 0; i < result.n_times(); ++i) {
        double a = result.species_data()[i];
        CHECK_CLOSE(a, std::round(a), 1e-12, "SSA trajectory should stay integer-valued");
    }

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: Observable group totals are computed correctly
// ═══════════════════════════════════════════════════════════════════════════════

int test_observables() {
    auto model = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));
    bngsim::CvodeSimulator sim(model);

    bngsim::TimeSpec times{0.0, 10.0, 11};
    auto result = sim.run(times);

    // A_tot = species[0], B_tot = species[1]
    // Observables should match species for this simple model
    for (int i = 0; i < result.n_times(); ++i) {
        double A = result.species_data()[i * 2 + 0];
        double A_obs = result.observable_data()[i * 2 + 0];
        CHECK_CLOSE(A_obs, A, 1e-10,
                    "Observable A_tot at t=" + std::to_string(result.time()[i]));
    }

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: C API basic workflow
// ═══════════════════════════════════════════════════════════════════════════════

int test_c_api() {
    BNGModel* model = bng_model_create(data_path("simple_decay.net").c_str());
    CHECK(model != nullptr, "bng_model_create should succeed");

    CHECK(bng_n_species(model) == 2, "2 species");
    CHECK(bng_n_reactions(model) == 1, "1 reaction");

    double k1;
    CHECK(bng_get_param(model, "k1", &k1) == 0, "get_param should succeed");
    CHECK_CLOSE(k1, 0.1, 1e-15, "k1 value via C API");

    CHECK(bng_set_param(model, "k1", 0.5) == 0, "set_param should succeed");

    BNGResult* result = bng_simulate_ode(model, 0.0, 10.0, 11, 1e-8, 1e-8);
    CHECK(result != nullptr, "bng_simulate_ode should succeed");
    CHECK(bng_result_n_times(result) == 11, "11 time points");

    const double* t = bng_result_time(result);
    CHECK(t != nullptr, "time pointer should be valid");
    CHECK_CLOSE(t[0], 0.0, 1e-15, "t[0]");
    CHECK_CLOSE(t[10], 10.0, 1e-10, "t[10]");

    bng_result_free(result);
    bng_reset(model);
    bng_model_free(model);

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: Reserved names API
// ═══════════════════════════════════════════════════════════════════════════════

int test_reserved_names() {
    auto names = bngsim::reserved_names();
    CHECK(names.constants.size() == 7, "7 reserved constants");
    CHECK(names.functions.size() > 30, ">30 reserved functions");
    CHECK(names.constants[0] == "_pi", "First constant is _pi");
    CHECK(names.functions[0] == "time", "First function is time");

    // C API
    int n_const = 0;
    const char** consts = bng_reserved_constants(&n_const);
    CHECK(n_const == 7, "C API: 7 constants");
    CHECK(consts != nullptr, "C API: non-null");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: gdat/cdat file export
// ═══════════════════════════════════════════════════════════════════════════════

// ═══════════════════════════════════════════════════════════════════════════════
// Test: Result sizes its buffers in size_t (issue #1524)
// ═══════════════════════════════════════════════════════════════════════════════
//
// The block sizes and row offsets were int products, which wrap past 2^31
// values: 65537 times x 65536 species came to a one-row buffer that every
// record() then wrote past. A wrap that large needs 16 GB to observe, so this
// pins the two ends that need none: rows land where they should, and a request
// no buffer can hold is refused before anything is allocated. As int,
// INT_MAX x INT_MAX came to 1.

int test_result_sizes_in_size_t() {
    bngsim::Result r;
    r.allocate(3, 4, 2);
    CHECK(r.time().size() == 3, "3 time rows");
    CHECK(r.species_data().size() == 12, "3 x 4 species values");
    CHECK(r.observable_data().size() == 6, "3 x 2 observable values");
    const double species[4] = {1.0, 2.0, 3.0, 4.0};
    const double observables[2] = {5.0, 6.0};
    r.record(2, 7.0, species, observables);
    CHECK(r.time()[2] == 7.0, "row 2 time");
    CHECK(r.species_data()[8] == 1.0 && r.species_data()[11] == 4.0, "row 2 species");
    CHECK(r.observable_data()[4] == 5.0 && r.observable_data()[5] == 6.0, "row 2 observables");

    const int big = std::numeric_limits<int>::max();
    auto throws_length_error = [](auto &&allocate) {
        try {
            allocate();
        } catch (const std::length_error &) {
            return true;
        }
        return false;
    };
    CHECK(throws_length_error([&] {
              bngsim::Result huge;
              huge.allocate(big, big, 0);
          }),
          "allocate(INT_MAX, INT_MAX, 0) refused");
    CHECK(throws_length_error([&] {
              bngsim::Result huge;
              huge.allocate_sensitivities(big, big, big);
          }),
          "allocate_sensitivities(INT_MAX, INT_MAX, INT_MAX) refused");
    CHECK(throws_length_error([&] {
              bngsim::Result huge;
              huge.allocate_observable_sensitivities_ic(big, big, big);
          }),
          "allocate_observable_sensitivities_ic(INT_MAX, INT_MAX, INT_MAX) refused");

    bool negative_refused = false;
    try {
        bngsim::Result neg;
        neg.allocate(-1, 2, 2);
    } catch (const std::invalid_argument &) {
        negative_refused = true;
    }
    CHECK(negative_refused, "allocate(-1, 2, 2) refused");
    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: every backend refuses a schedule it cannot walk (issues #1504, #1523)
// ═══════════════════════════════════════════════════════════════════════════════
//
// An empty grid ran off an empty t_out (CvodeSimulator::run read its ends
// through a null pointer); a time that is not finite is a target CVODE
// integrates toward inside one CVode call, where the budget is never checked.

int test_unwalkable_schedules_are_refused() {
    auto model = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    std::vector<bngsim::TimeSpec> bad(5);
    bad[0].n_points = 0;
    bad[1].n_points = -1;
    bad[2].t_end = inf;
    bad[3].t_start = nan;
    bad[4].t_end = 10.0;
    bad[4].sample_times = {0.0, nan, 10.0};

    auto refused = [](auto &&run) {
        try {
            run();
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };
    for (size_t i = 0; i < bad.size(); ++i) {
        bngsim::CvodeSimulator ode(model);
        CHECK(refused([&] { ode.run(bad[i]); }), "CvodeSimulator refuses schedule " << i);
        bngsim::SsaSimulator ssa(model);
        CHECK(refused([&] { ssa.run(bad[i], 1, 1.0); }), "SsaSimulator refuses schedule " << i);
    }

    bngsim::TimeSpec good;
    good.t_end = 10.0;
    good.n_points = 3;
    bngsim::CvodeSimulator ode(model);
    CHECK(ode.run(good).n_times() == 3, "a walkable grid still runs");
    return 0;
}

int test_file_export() {
    auto model = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));
    bngsim::CvodeSimulator sim(model);
    bngsim::TimeSpec times{0.0, 10.0, 11};
    auto result = sim.run(times);

    // Export to temporary files (will be in build dir)
    result.to_gdat("test_output.gdat");
    result.to_cdat("test_output.cdat");

    // Check files exist and have content
    FILE* f = fopen("test_output.gdat", "r");
    CHECK(f != nullptr, "gdat file should exist");
    fclose(f);

    f = fopen("test_output.cdat", "r");
    CHECK(f != nullptr, "cdat file should exist");
    fclose(f);

    // Clean up
    std::remove("test_output.gdat");
    std::remove("test_output.cdat");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: to_gdat function-column flags (print_functions / print_rate_laws)
// ═══════════════════════════════════════════════════════════════════════════════

int test_gdat_function_columns() {
    // func_composition has user functions (fRate0, fRate_cond) AND synthetic
    // rate laws (_rateLaw1, _rateLaw2). Issue #58: headers are always bare
    // (no "()"); _rateLawN omitted unless print_rate_laws.
    auto model = bngsim::NetworkModel::from_net(data_path("func_composition.net"));
    bngsim::CvodeSimulator sim(model);
    bngsim::TimeSpec times{0.0, 1.0, 3};
    auto result = sim.run(times);

    auto header_of = [](const std::string &path) {
        std::ifstream in(path);
        std::string line;
        std::getline(in, line);
        return line;
    };

    // (1) default: observables only, no function columns.
    result.to_gdat("tg_default.gdat");
    std::string h = header_of("tg_default.gdat");
    CHECK(h.find("fRate0") == std::string::npos, "default omits user functions");
    CHECK(h.find("_rateLaw") == std::string::npos, "default omits rate laws");

    // (2) print_functions: user functions, bare, no rate laws.
    result.to_gdat("tg_funcs.gdat", true);
    h = header_of("tg_funcs.gdat");
    CHECK(h.find("fRate0") != std::string::npos, "print_functions includes fRate0");
    CHECK(h.find("fRate_cond") != std::string::npos, "print_functions includes fRate_cond");
    CHECK(h.find("()") == std::string::npos, "headers are bare (no parens)");
    CHECK(h.find("_rateLaw") == std::string::npos, "print_functions alone omits rate laws");

    // (3) print_rate_laws only: rate laws, bare, no user functions.
    result.to_gdat("tg_rl.gdat", false, true);
    h = header_of("tg_rl.gdat");
    CHECK(h.find("_rateLaw1") != std::string::npos, "print_rate_laws includes _rateLaw1");
    CHECK(h.find("_rateLaw2") != std::string::npos, "print_rate_laws includes _rateLaw2");
    CHECK(h.find("()") == std::string::npos, "rate-law headers are bare");
    CHECK(h.find("fRate0") == std::string::npos, "print_rate_laws alone omits user functions");

    // (4) both: declared order fRate0, _rateLaw1, _rateLaw2, fRate_cond.
    result.to_gdat("tg_both.gdat", true, true);
    h = header_of("tg_both.gdat");
    const size_t p0 = h.find("fRate0");
    const size_t p1 = h.find("_rateLaw1");
    const size_t p2 = h.find("_rateLaw2");
    const size_t p3 = h.find("fRate_cond");
    CHECK(p0 != std::string::npos && p1 != std::string::npos && p2 != std::string::npos &&
              p3 != std::string::npos,
          "all four function columns present");
    CHECK(p0 < p1 && p1 < p2 && p2 < p3, "columns appear in declared order");
    CHECK(h.find("()") == std::string::npos, "combined headers are bare");

    for (const char *f : {"tg_default.gdat", "tg_funcs.gdat", "tg_rl.gdat", "tg_both.gdat"}) {
        std::remove(f);
    }
    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: set_outputs leaves the model as update_observables + evaluate_functions
// leave it (issue #2162). A compiled row hands its outputs to a state switch's
// rest check this way where the check's read plan is the whole model, so every
// slot the two write has to hold what they write, and no other slot may move.
// ═══════════════════════════════════════════════════════════════════════════════
int test_set_outputs_leaves_the_model_as_evaluated() {
    auto model = bngsim::NetworkModel::from_net(data_path("func_composition.net"));
    const int ns = model.n_species();
    CHECK(ns == 3 && model.n_functions() == 4 && model.observables().size() == 3,
          "func_composition.net: 3 species, 4 functions, 3 observables");
    auto &sp = const_cast<std::vector<bngsim::Species> &>(model.species());
    auto sync = [&](double t, const std::vector<double> &x) {
        for (int i = 0; i < ns; ++i)
            sp[static_cast<size_t>(i)].concentration = x[static_cast<size_t>(i)];
        model.update_observables(x.data());
        model.evaluate_functions(t);
    };
    // fRate_cond reads k2*C_tot where 0 <= A_tot <= 200, and 0 past it.
    const std::vector<double> x1 = {150.0, 20.0, 30.0};
    const std::vector<double> x2 = {250.0, 5.0, 60.0};
    sync(3.0, x1);
    std::vector<double> obs1;
    for (const auto &o : model.observables())
        obs1.push_back(o.total);
    const std::vector<double> fvals1 = model.function_value_cache();
    std::vector<double> params1;
    for (const auto &p : model.parameters())
        params1.push_back(p.value);
    sync(7.0, x2);
    CHECK(model.function_value_cache() != fvals1 && model.current_time() == 7.0,
          "the model moved to another state and time");

    model.set_outputs(3.0, obs1.data(), fvals1.data());
    CHECK(model.current_time() == 3.0, "the clock is the outputs' time");
    for (size_t j = 0; j < obs1.size(); ++j)
        CHECK(model.observables()[j].total == obs1[j], "observable " << j << "'s total");
    CHECK(model.function_value_cache() == fvals1, "the function value cache");
    for (size_t k = 0; k < params1.size(); ++k)
        CHECK(model.parameters()[k].value == params1[k],
              "parameter " << model.parameters()[k].name << " (function-bound or not)");
    for (int i = 0; i < ns; ++i)
        CHECK(model.species()[static_cast<size_t>(i)].concentration == x2[static_cast<size_t>(i)],
              "species " << i << " is left where it was");
    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Regression: Fix #1 — time() in functional rate laws tracks simulation time
// ═══════════════════════════════════════════════════════════════════════════════

int test_fix1_time_in_functions() {
    auto model = bngsim::NetworkModel::from_net(data_path("time_dependent_func.net"));
    bngsim::CvodeSimulator sim(model);

    // Rate = (time()+1) * A, A is constant (appears in both reactants and products).
    // So dB/dt = (t+1)*1, B(t) = t^2/2 + t
    bngsim::TimeSpec times{0.0, 10.0, 11};
    auto result = sim.run(times);

    // At t=10: B = 10^2/2 + 10 = 60
    double B_10 = result.species_data()[(result.n_times() - 1) * 2 + 1];
    CHECK_CLOSE(B_10, 60.0, 0.1, "B(10) should be ~60 with time-dependent rate");

    // At t=0: B = 0
    double B_0 = result.species_data()[0 * 2 + 1];
    CHECK_CLOSE(B_0, 0.0, 1e-10, "B(0) should be 0");

    // At t=5: B = 25/2 + 5 = 17.5
    double B_5 = result.species_data()[5 * 2 + 1];
    CHECK_CLOSE(B_5, 17.5, 0.1, "B(5) should be ~17.5");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Regression: Fix #2 — SSA propensity for homodimerization (repeated reactants)
// ═══════════════════════════════════════════════════════════════════════════════

int test_fix2_ssa_homodimer() {
    auto model = bngsim::NetworkModel::from_net(data_path("homodimer_ssa.net"));
    bngsim::SsaSimulator sim(model);

    // A(0)=1, reaction 1,1->2 with 0.5*k1
    // Propensity = 0.5 * k1 * 1 * (1-1) = 0 (falling factorial)
    // SSA should never fire — A stays at 1
    bngsim::TimeSpec times{0.0, 100.0, 11};
    auto result = sim.run(times, 42);

    // A should remain 1 throughout
    for (int i = 0; i < result.n_times(); ++i) {
        double A = result.species_data()[i * 2 + 0];
        CHECK_CLOSE(A, 1.0, 1e-10,
                    "A should stay at 1 (homodimer can't fire with 1 molecule)");
    }

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Regression: Fix #3 — SSA honors fixed ($) species
// ═══════════════════════════════════════════════════════════════════════════════

int test_fix3_ssa_fixed_species() {
    auto model = bngsim::NetworkModel::from_net(data_path("fixed_species.net"));
    bngsim::SsaSimulator sim(model);

    bngsim::TimeSpec times{0.0, 50.0, 51};
    auto result = sim.run(times, 42);

    // $A should stay at 100 throughout
    for (int i = 0; i < result.n_times(); ++i) {
        double A = result.species_data()[i * 2 + 0];
        CHECK_CLOSE(A, 100.0, 1e-10,
                    "Fixed species $A should stay constant in SSA");
    }

    // B should have grown (reactions still fire, producing B)
    double B_end = result.species_data()[(result.n_times() - 1) * 2 + 1];
    CHECK(B_end > 0.0, "B should have grown via $A -> B");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Regression: Issue #41 — .net loader honors `$` clamp marker after
// `@<compartment>::` prefix (cBNGL form emitted by BNG2.pl).
// ═══════════════════════════════════════════════════════════════════════════════

int test_issue41_compartmental_fixed_species() {
    auto model = bngsim::NetworkModel::from_net(data_path("sink_compart.net"));

    const auto& sp = model.species();
    CHECK(sp.size() == 2, "Expected 2 species");

    // The `$` marker is stripped from the stored name; the
    // `@compartment::` prefix is preserved.
    CHECK(sp[0].name == "@CP::X()", "Species 0 keeps compartment prefix");
    CHECK(sp[0].fixed == false, "Species 0 (X) is not fixed");
    CHECK(sp[1].name == "@CP::Sink()", "Species 1 has `$` stripped, prefix kept");
    CHECK(sp[1].fixed == true, "Species 1 (Sink) is recognized as fixed");

    // Behavioural: under ODE, Sink must stay at its IC (0) even though
    // X -> Sink fires; without the loader fix this drifts upward.
    bngsim::CvodeSimulator sim(model);
    bngsim::TimeSpec times{0.0, 10.0, 11};
    auto result = sim.run(times);

    for (int i = 0; i < result.n_times(); ++i) {
        double sink_i = result.species_data()[i * 2 + 1];
        CHECK_CLOSE(sink_i, 0.0, 1e-10,
                    "Clamped @CP::Sink() must stay at IC under ODE");
    }
    double x_end = result.species_data()[(result.n_times() - 1) * 2 + 0];
    CHECK(x_end < 1.0, "Free X should drain under X -> Sink");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Regression: Fix #4 — C API null safety
// ═══════════════════════════════════════════════════════════════════════════════

int test_fix4_c_api_null_safety() {
    // These should return errors, not crash
    CHECK(bng_model_create(nullptr) == nullptr, "null path returns null");
    CHECK(bng_get_param(nullptr, "k1", nullptr) == -1, "null model returns -1");
    CHECK(bng_set_param(nullptr, "k1", 1.0) == -1, "null model returns -1");
    CHECK(bng_simulate_ode(nullptr, 0, 10, 11, 1e-8, 1e-8) == nullptr,
          "null model returns null");
    CHECK(bng_simulate_ssa(nullptr, 0, 10, 11, 42) == nullptr,
          "null model returns null");

    // Create a valid model, then test null param name and output pointer
    BNGModel* model = bng_model_create(data_path("simple_decay.net").c_str());
    CHECK(model != nullptr, "valid model creates OK");

    CHECK(bng_set_param(model, nullptr, 1.0) == -1, "null name returns -1");
    CHECK(bng_get_param(model, nullptr, nullptr) == -1, "null name returns -1");
    double val;
    CHECK(bng_get_param(model, "k1", nullptr) == -1, "null output returns -1");

    bng_model_free(model);
    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Regression: Fix #5 — Species from expression-valued parameters
// ═══════════════════════════════════════════════════════════════════════════════

int test_fix5_expr_param_species() {
    auto model = bngsim::NetworkModel::from_net(data_path("expr_param_species.net"));

    // p = 2+3 = 5. Species A should start at 5, not 2.
    CHECK_CLOSE(model.get_param("p"), 5.0, 1e-10, "p should be 5 (=2+3)");
    CHECK_CLOSE(model.species()[0].concentration, 5.0, 1e-10,
                "A(0) should be 5 from expression param p=2+3");
    CHECK_CLOSE(model.species()[0].initial_conc, 5.0, 1e-10,
                "A initial_conc should be 5");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Regression: Fix #6 — set_param on ConstantExpression detaches expression
// ═══════════════════════════════════════════════════════════════════════════════

int test_fix6_set_param_const_expr() {
    // Model has: d__FREE=70 (Constant), d=d__FREE (ConstantExpression)
    // Bug: set_param("d", 27) was overwritten by re-evaluation of "d = d__FREE"
    // Fix: set_param detaches expression, so d stays at 27
    auto model = bngsim::NetworkModel::from_net(data_path("const_expr_setparam.net"));

    // Verify initial state
    CHECK_CLOSE(model.get_param("d__FREE"), 70.0, 1e-10, "d__FREE initial");
    CHECK_CLOSE(model.get_param("d"), 70.0, 1e-10, "d initial (= d__FREE)");

    // Set d directly to 27 (like BNG's setParameter("d", 27))
    model.set_param("d", 27.0);
    CHECK_CLOSE(model.get_param("d"), 27.0, 1e-10,
                "d should be 27 after set_param (not reverted to d__FREE)");
    CHECK_CLOSE(model.get_param("d__FREE"), 70.0, 1e-10,
                "d__FREE should still be 70");

    // Changing d__FREE should NOT affect d anymore (expression detached)
    model.set_param("d__FREE", 99.0);
    CHECK_CLOSE(model.get_param("d__FREE"), 99.0, 1e-10, "d__FREE updated");
    CHECK_CLOSE(model.get_param("d"), 27.0, 1e-10,
                "d should still be 27 (detached from d__FREE)");

    // Clone should preserve the detached state
    auto clone = model.clone();
    CHECK_CLOSE(clone.get_param("d"), 27.0, 1e-10,
                "cloned d should be 27 (detached)");
    CHECK_CLOSE(clone.get_param("d__FREE"), 99.0, 1e-10,
                "cloned d__FREE should be 99");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// SSA propensity: A+A+B → C (mixed repeated + distinct)
// ═══════════════════════════════════════════════════════════════════════════════

int test_ssa_aab_propensity() {
    // A(0)=1, B(0)=10: propensity = 0.5*k*1*(1-1)*10 = 0 → stuck
    auto model = bngsim::NetworkModel::from_net(data_path("ssa_aab.net"));
    bngsim::SsaSimulator sim(model);

    bngsim::TimeSpec times{0.0, 100.0, 11};
    auto result = sim.run(times, 42);

    // A should stay at 1 (can't pick 2 A's from 1)
    for (int i = 0; i < result.n_times(); ++i) {
        double A = result.species_data()[i * 3 + 0];
        CHECK_CLOSE(A, 1.0, 1e-10, "A+A+B: A should stay 1 when nA=1");
    }
    // C should stay at 0
    double C_end = result.species_data()[(result.n_times() - 1) * 3 + 2];
    CHECK_CLOSE(C_end, 0.0, 1e-10, "A+A+B: C should stay 0 when nA=1");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// SSA propensity: A+A+A → C (homotrimer)
// ═══════════════════════════════════════════════════════════════════════════════

int test_ssa_aaa_propensity() {
    // A(0)=2: propensity = (1/6)*k*2*1*0 = 0 → stuck (need 3 molecules)
    auto model = bngsim::NetworkModel::from_net(data_path("ssa_aaa.net"));
    bngsim::SsaSimulator sim(model);

    bngsim::TimeSpec times{0.0, 100.0, 11};
    auto result = sim.run(times, 42);

    // A should stay at 2 (falling factorial 2*1*0 = 0)
    for (int i = 0; i < result.n_times(); ++i) {
        double A = result.species_data()[i * 2 + 0];
        CHECK_CLOSE(A, 2.0, 1e-10, "A+A+A: A should stay 2 when nA=2");
    }
    // C should stay at 0
    double C_end = result.species_data()[(result.n_times() - 1) * 2 + 1];
    CHECK_CLOSE(C_end, 0.0, 1e-10, "A+A+A: C should stay 0 when nA=2");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// SSA propensity: A+B+C → D (all distinct, one zero blocks reaction)
// ═══════════════════════════════════════════════════════════════════════════════

int test_ssa_abc_propensity() {
    // A(0)=5, B(0)=3, C(0)=0: propensity = k*5*3*0 = 0 → stuck
    auto model = bngsim::NetworkModel::from_net(data_path("ssa_abc.net"));
    bngsim::SsaSimulator sim(model);

    bngsim::TimeSpec times{0.0, 100.0, 11};
    auto result = sim.run(times, 42);

    // All species should be unchanged (C=0 blocks the reaction)
    for (int i = 0; i < result.n_times(); ++i) {
        double A = result.species_data()[i * 4 + 0];
        double B = result.species_data()[i * 4 + 1];
        double C = result.species_data()[i * 4 + 2];
        double D = result.species_data()[i * 4 + 3];
        CHECK_CLOSE(A, 5.0, 1e-10, "A+B+C: A should stay 5");
        CHECK_CLOSE(B, 3.0, 1e-10, "A+B+C: B should stay 3");
        CHECK_CLOSE(C, 0.0, 1e-10, "A+B+C: C should stay 0");
        CHECK_CLOSE(D, 0.0, 1e-10, "A+B+C: D should stay 0");
    }

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: Sat rate law loads via loader-level rewrite (deprecated → Functional)
// ═══════════════════════════════════════════════════════════════════════════════
//
// The loader (src/net_file_loader.cpp:rewrite_legacy_sat_hill_rate_laws)
// auto-rewrites the deprecated `Sat k K` token into an equivalent Functional
// rate law and records a deprecation warning on the model. The Python
// equivalent lives in test_new_features.py::TestSatHillNetRewrite.

int test_sat_loads_with_rewrite_warning() {
    auto model = bngsim::NetworkModel::from_net(data_path("sat_rewrite.net"));

    CHECK(model.n_reactions() == 1, "expected 1 reaction post-rewrite");

    const auto warnings = model.load_warnings();
    CHECK(!warnings.empty(), "rewrite should emit at least one load warning");
    const std::string joined = [&]() {
        std::string out;
        for (const auto &w : warnings) {
            out += w;
            out += '\n';
        }
        return out;
    }();
    CHECK(joined.find("Legacy/deprecated") != std::string::npos,
          "warning should label the rewrite as legacy/deprecated: " + joined);
    CHECK(joined.find("Sat") != std::string::npos, "warning should mention 'Sat': " + joined);
    CHECK(joined.find("Functional") != std::string::npos,
          "warning should point at the Functional replacement: " + joined);
    CHECK(joined.find("k/(K+S)") != std::string::npos,
          "warning should show the k/(K+S) formula: " + joined);
    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: Hill rate law loads via loader-level rewrite (deprecated → Functional)
// ═══════════════════════════════════════════════════════════════════════════════

int test_hill_loads_with_rewrite_warning() {
    auto model = bngsim::NetworkModel::from_net(data_path("hill_rewrite.net"));

    CHECK(model.n_reactions() == 1, "expected 1 reaction post-rewrite");

    const auto warnings = model.load_warnings();
    CHECK(!warnings.empty(), "rewrite should emit at least one load warning");
    const std::string joined = [&]() {
        std::string out;
        for (const auto &w : warnings) {
            out += w;
            out += '\n';
        }
        return out;
    }();
    CHECK(joined.find("Legacy/deprecated") != std::string::npos,
          "warning should label the rewrite as legacy/deprecated: " + joined);
    CHECK(joined.find("Hill") != std::string::npos, "warning should mention 'Hill': " + joined);
    CHECK(joined.find("Functional") != std::string::npos,
          "warning should point at the Functional replacement: " + joined);
    CHECK(joined.find("Vmax*S") != std::string::npos,
          "warning should show the Vmax*S formula: " + joined);
    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: MM tQSSA simulation — E + S → E + P
// ═══════════════════════════════════════════════════════════════════════════════

int test_mm_tqssa() {
    auto model = bngsim::NetworkModel::from_net(data_path("mm_tqssa.net"));

    CHECK(model.n_species() == 3, "Expected 3 species");
    CHECK(model.n_reactions() == 1, "Expected 1 reaction");

    bngsim::CvodeSimulator sim(model);
    bngsim::TimeSpec times{0.0, 200.0, 201};
    auto result = sim.run(times);

    // Conservation: E should stay constant (catalyst)
    for (int i = 0; i < result.n_times(); ++i) {
        double E = result.species_data()[i * 3 + 0];
        CHECK_CLOSE(E, 10.0, 1e-6, "E (enzyme) should be conserved");
    }

    // Conservation: S + P = S_0 = 100
    for (int i = 0; i < result.n_times(); ++i) {
        double S = result.species_data()[i * 3 + 1];
        double P = result.species_data()[i * 3 + 2];
        CHECK_CLOSE(S + P, 100.0, 1e-4, "S + P should be conserved");
    }

    // Substrate should decrease over time
    int last = result.n_times() - 1;
    double S_end = result.species_data()[last * 3 + 1];
    double P_end = result.species_data()[last * 3 + 2];
    CHECK(S_end < 10.0, "S should decrease substantially by t=200");
    CHECK(P_end > 90.0, "P should increase substantially by t=200");

    // tQSSA specific: verify initial rate.
    // At t=0: E=10, S=100, Km=50, kcat=1
    // delta = S - Km - E = 100 - 50 - 10 = 40
    // sFree = 0.5*(40 + sqrt(40^2 + 4*50*100)) = 0.5*(40 + sqrt(1600+20000))
    //       = 0.5*(40 + sqrt(21600)) = 0.5*(40 + 146.969) = 93.485
    // rate  = 1 * 93.485 * 10 / (50 + 93.485) = 934.85 / 143.485 = 6.515
    //
    // Compare with sQSSA: rate = kcat * E * S / (Km + S) = 1*10*100/150 = 6.667
    // The tQSSA rate is slightly lower because it accounts for enzyme-bound substrate.
    //
    // Check P at small t ≈ rate * dt
    double P_1 = result.species_data()[1 * 3 + 2];
    double dt = result.time()[1] - result.time()[0];
    double approx_rate = P_1 / dt;
    CHECK(approx_rate > 6.0, "Initial MM rate should be > 6.0");
    CHECK(approx_rate < 7.0, "Initial MM rate should be < 7.0");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: MM tQSSA at a stiff root ratio (GH #89)
//
// mm_tqssa.net sits at |delta|/sqrt(4*Km*S) ~ 1, where every way of writing the
// root agrees; so does every MM model in the corpus. mm_tqssa_stiff.net sits at
// ~1e7, where the textbook 0.5*(delta + D) has lost all but two digits of the
// RATE and the chain rule through sFree has the wrong SIGN for d(rate)/dE.
//
// Reference values are mpmath at 50 decimal digits (see the fixture header). They
// are hard-coded rather than recomputed in long double, which is 64-bit on arm64
// and would silently become a self-comparison.
// ═══════════════════════════════════════════════════════════════════════════════

// Issue #763: the state-switch jump reads the flux of each switch's own
// reactions. Which switches must share one dt*/dθ, and whether a tangent
// crossing jumps, are judged against the rounding of the gross flux those
// reactions are summed from, so a pool whose production and consumption cancel
// still reports the size of those terms.
int test_gross_flux_balanced_pool() {
    auto model = bngsim::NetworkModel::from_net(data_path("gross_flux_balanced_pool.net"));
    CHECK(model.n_species() == 3, "Expected 3 species");

    std::vector<double> y = {1e8, 0.0, 5.0}, f(3), net(3), g(3);
    model.compute_derivs(0.0, y.data(), f.data());
    model.compute_flux_split(0.0, y.data(), nullptr, net.data(), g.data());
    for (int i = 0; i < 3; ++i) {
        CHECK_CLOSE(net[i], f[i], 1e-9, "over every reaction, net flux is dx/dt");
    }

    CHECK_CLOSE(f[0], 0.0, 1e-30, "the pool is at steady state");
    CHECK_CLOSE(g[0], 2e7, 1e-6, "the pool's gross flux is both of its terms");
    CHECK_CLOSE(f[1], 20.0, 1e-12, "C is made two at a time from S at k2*S");
    CHECK_CLOSE(g[1], 20.0, 1e-12, "a one-signed flux is its own gross flux");
    CHECK_CLOSE(f[2], 0.0, 1e-30, "a fixed species does not move");
    CHECK_CLOSE(g[2], 0.0, 1e-30, "and reports no flux");

    // A subset: only the pool's synthesis (reaction 0).
    const std::vector<int> only_synthesis = {0};
    model.compute_flux_split(0.0, y.data(), &only_synthesis, net.data(), g.data());
    CHECK_CLOSE(net[0], 1e7, 1e-6, "the subset's net flux is its own term");
    CHECK_CLOSE(g[0], 1e7, 1e-6, "and so is its gross flux");
    CHECK_CLOSE(net[1], 0.0, 1e-30, "a species outside the subset gets nothing");
    return 0;
}

int test_mm_tqssa_stiff_root() {
    // 50-digit references, rounded to double. See tests/data/mm_tqssa_stiff.net.
    const double ref_sfree = 2.2271714922024141071e-11;
    const double ref_rate = 39.99999999995545657;
    const double ref_dE = 4.9602928556791156198e-15;
    const double ref_dS = 1.9999999999977678682;

    auto rel = [](double got, double want) { return std::abs(got - want) / std::abs(want); };

    // 1. The shared root helper, called directly.
    {
        auto q = bngsim::mm_tqssa(1.0e-8, 9000.0, 20.0);
        CHECK(rel(q.sFree, ref_sfree) < 1e-14,
              "mm_tqssa root at ratio 1e7 (rel=" + std::to_string(rel(q.sFree, ref_sfree)) + ")");
        // The form it replaced, evaluated here so the regression is visible in
        // the failure message rather than only in the issue.
        double delta = 20.0 - 1.0e-8 - 9000.0;
        double textbook = 0.5 * (delta + std::sqrt(delta * delta + 4.0 * 1.0e-8 * 20.0));
        CHECK(rel(textbook, ref_sfree) > 1e-3, "the textbook root really is wrong here");
    }

    // 2. The interpreted RHS. Reaction is E + S -> E + P, so ydot = (0, -rate, +rate).
    auto model = bngsim::NetworkModel::from_net(data_path("mm_tqssa_stiff.net"));
    CHECK(model.n_species() == 3, "Expected 3 species");

    std::vector<double> y = {9000.0, 20.0, 0.0}, f(3);
    model.compute_derivs(0.0, y.data(), f.data());
    CHECK(rel(-f[1], ref_rate) < 1e-14,
          "interpreted MM rate at ratio 1e7 (rel=" + std::to_string(rel(-f[1], ref_rate)) + ")");
    CHECK_CLOSE(f[2], -f[1], 1e-12, "P gains exactly what S loses");
    CHECK_CLOSE(f[0], 0.0, 1e-30, "the enzyme is conserved");

    // 3. The closed-form analytical Jacobian at the same point. d(rate)/dE is
    //    ~1e-15 against a d(rate)/dS of ~2, so this is where the old grouping
    //    returned -3.8e-05 — nine orders out, and negative.
    const auto& ajd = model.analytical_jacobian();
    CHECK(ajd.available && ajd.mm_reactions.size() == 1, "MM analytical Jac built");
    std::vector<double> J(9);
    model.fill_dense_analytical_jacobian(0.0, y.data(), J.data());
    double dE = J[0 * 3 + 2]; // d(ydot[P])/d(E) = +d(rate)/dE
    double dS = J[1 * 3 + 2]; // d(ydot[P])/d(S) = +d(rate)/dS
    CHECK(dE > 0.0, "d(rate)/dE is positive — more enzyme cannot slow the reaction");
    CHECK(rel(dE, ref_dE) < 1e-12,
          "MM d(rate)/dE at ratio 1e7 (rel=" + std::to_string(rel(dE, ref_dE)) + ")");
    CHECK(rel(dS, ref_dS) < 1e-14,
          "MM d(rate)/dS at ratio 1e7 (rel=" + std::to_string(rel(dS, ref_dS)) + ")");
    CHECK_CLOSE(J[0 * 3 + 1], -dE, 1e-30, "S row mirrors the P row");
    CHECK_CLOSE(J[1 * 3 + 1], -dS, 1e-30, "S row mirrors the P row");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: MM tQSSA below zero substrate (GH #93)
//
// compute_rxn_rate used to floor sFree at 0 while mm_tqssa_derivatives guarded on
// sFree > 0, so for S < 0 the engine returned rate = 0 and a zero Jacobian while
// the *emitted* C returned a varying rate — the two backends disagreed and the
// emitted artifact contradicted itself.
//
// Asserting the RHS against the Jacobian is not enough to catch that: both were 0
// below zero, so they agreed. This test pins the interpreted path to hard-coded
// 60-digit references instead, so a re-introduced clamp fails on the value.
//
// S < 0 is reachable in ordinary use: it is the substrate-exhaustion endgame,
// where CVODE routinely oversteps zero.
// ═══════════════════════════════════════════════════════════════════════════════

int test_mm_tqssa_negative_substrate() {
    // mm_tqssa.net at kcat=1, Km=50, E=10, S=-5. 60-digit references (mpmath),
    // rounded to double. The pre-#93 engine returned exactly 0 for all four.
    const double ref_sfree = -4.105458270998632;
    const double ref_rate = -0.8945417290013681;
    const double ref_dE = -0.07229308911165548;
    const double ref_dS = 0.19184218278603166;

    auto rel = [](double got, double want) { return std::abs(got - want) / std::abs(want); };

    // 1. The shared root helper: negative, and the denominator it is guarded on
    //    is still positive (Km + sFree vanishes only when Km*E == 0).
    {
        auto q = bngsim::mm_tqssa(50.0, 10.0, -5.0);
        CHECK(rel(q.sFree, ref_sfree) < 1e-14, "mm_tqssa root below zero substrate");
        CHECK(q.KpsF > 0.0, "Km + sFree stays positive for Km, E > 0");
        CHECK(q.D > 0.0, "D is real below zero — delta^2 + 4*Km*S = (S+Km-E)^2 + 4*Km*E");
    }

    // 2. The interpreted RHS is live, and restoring: rate < 0 means dS/dt > 0,
    //    pushing the substrate back toward zero rather than leaving it stranded
    //    in a flat dead zone the way the clamp did.
    auto model = bngsim::NetworkModel::from_net(data_path("mm_tqssa.net"));
    std::vector<double> y = {10.0, -5.0, 0.0}, f(3);
    model.compute_derivs(0.0, y.data(), f.data());
    CHECK(rel(-f[1], ref_rate) < 1e-14, "interpreted MM rate below zero substrate");
    CHECK(f[1] > 0.0, "dS/dt is restoring at S < 0");
    CHECK_CLOSE(f[0], 0.0, 1e-30, "the enzyme is still conserved");

    // 3. The closed-form Jacobian at the same state agrees that the rate varies.
    std::vector<double> J(9);
    model.fill_dense_analytical_jacobian(0.0, y.data(), J.data());
    double dE = J[0 * 3 + 2]; // d(ydot[P])/d(E)
    double dS = J[1 * 3 + 2]; // d(ydot[P])/d(S)
    CHECK(dE != 0.0, "the Jacobian must not report the rate as flat in E at S < 0");
    CHECK(rel(dE, ref_dE) < 1e-12, "MM d(rate)/dE below zero substrate");
    CHECK(rel(dS, ref_dS) < 1e-13, "MM d(rate)/dS below zero substrate");

    // 4. At S = 0 exactly — where every zero-IC species starts — the rate is 0
    //    but d(rate)/dS is NOT: it is kcat*E/(Km + E) = 10/60. The old guard
    //    reported 0 here, which is simply the wrong derivative; the unclamped
    //    rate is differentiable at S = 0, with equal one-sided derivatives.
    std::vector<double> y0 = {10.0, 0.0, 0.0};
    model.compute_derivs(0.0, y0.data(), f.data());
    CHECK_CLOSE(f[1], 0.0, 1e-30, "the rate really is 0 at S = 0");
    model.fill_dense_analytical_jacobian(0.0, y0.data(), J.data());
    CHECK_CLOSE(J[1 * 3 + 2], 10.0 / 60.0, 1e-14, "d(rate)/dS at S = 0 is kcat*E/(Km+E)");
    CHECK_CLOSE(J[0 * 3 + 2], 0.0, 1e-30, "d(rate)/dE at S = 0 is 0 (sFree is 0)");

    // 5. The one genuine degeneracy, Km + sFree <= 0, is guarded rather than
    //    evaluated as 0/0: no enzyme and a substrate driven past -Km.
    std::vector<double> yd = {0.0, -60.0, 0.0};
    model.compute_derivs(0.0, yd.data(), f.data());
    CHECK(std::isfinite(f[1]) && f[1] == 0.0, "E = 0 with S < -Km gives 0, not NaN");
    model.fill_dense_analytical_jacobian(0.0, yd.data(), J.data());
    for (int k = 0; k < 9; ++k)
        CHECK(std::isfinite(J[k]), "the Jacobian stays finite on the degenerate set");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: TFUN time-indexed — load .net with tfun(), simulate, verify interpolation
// ═══════════════════════════════════════════════════════════════════════════════

int test_tfun_time_indexed() {
    auto model = bngsim::NetworkModel::from_net(data_path("tfun_time_indexed.net"));

    CHECK(model.n_table_functions() == 1, "Should have 1 table function");
    CHECK(model.table_function_names()[0] == "cumNcases", "TFUN name");
    CHECK(model.n_functions() == 1, "Should have 1 function");

    bngsim::CvodeSimulator sim(model);
    bngsim::TimeSpec times{0.0, 7.0, 71};
    auto result = sim.run(times);

    // cumNcases(0) = 0, cumNcases(1) = 0, cumNcases(2) = 1, ...
    // At t=0.5: cumNcases = lerp(0, 0, 0.5) = 0
    // At t=1.5: cumNcases = lerp(0, 1, 0.5) = 0.5
    // dB/dt = cumNcases(t), so B = integral of cumNcases over [0,t]

    // B should be 0 at t=0
    double B_0 = result.species_data()[0 * 2 + 1];
    CHECK_CLOSE(B_0, 0.0, 1e-10, "B(0) should be 0");

    // B should be > 0 after t=2 (that's when cumNcases starts rising)
    // At t=7: cumNcases has been rising, B should be substantial
    int last = result.n_times() - 1;
    double B_end = result.species_data()[last * 2 + 1];
    CHECK(B_end > 10.0, "B(7) should be > 10 (integral of rising cumNcases)");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: TFUN parameter-indexed — response indexed by drug_conc
// ═══════════════════════════════════════════════════════════════════════════════

int test_tfun_param_indexed() {
    auto model = bngsim::NetworkModel::from_net(data_path("tfun_param_indexed.net"));

    CHECK(model.n_table_functions() == 1, "Should have 1 table function");
    CHECK(model.table_function_names()[0] == "response", "TFUN name");

    // drug_conc = 1.0 → response = 50.0 (from table: 1.0 → 50.0)
    // The reaction rate is response(drug_conc) = 50.0
    // So dA/dt = -50*A, dB/dt = 50*A → fast exponential decay
    bngsim::CvodeSimulator sim(model);
    bngsim::TimeSpec times{0.0, 1.0, 11};
    auto result = sim.run(times);

    // A should decrease substantially (rate = 50 * A)
    double A_end = result.species_data()[(result.n_times() - 1) * 2 + 0];
    CHECK(A_end < 1.0, "A should be nearly 0 at t=1 with rate=50");

    // Change drug_conc to 0.0 → response should be 0.0
    model.set_param("drug_conc", 0.0);
    model.reset();
    auto result2 = sim.run(times);
    double A_end2 = result2.species_data()[(result2.n_times() - 1) * 2 + 0];
    CHECK_CLOSE(A_end2, 100.0, 0.1, "A should stay ~100 when drug_conc=0 (response=0)");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: TFUN from in-memory arrays (add_table_function API)
// ═══════════════════════════════════════════════════════════════════════════════

int test_tfun_from_arrays() {
    auto model = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));

    // Add a table function programmatically, indexed by time
    std::vector<double> xs = {0.0, 5.0, 10.0, 50.0};
    std::vector<double> ys = {1.0, 1.0,  2.0,  2.0};
    model.add_table_function("scale_factor", xs, ys, "time");

    CHECK(model.n_table_functions() == 1, "Should have 1 table function");

    // Evaluate at various times via the internal tfun_ prefixed name
    model.set_current_time(0.0);
    auto& eval = model.evaluator();
    int expr_id = eval.compile("tfun_scale_factor()");

    model.set_current_time(0.0);
    CHECK_CLOSE(eval.evaluate(expr_id), 1.0, 1e-10, "scale_factor(0) = 1.0");

    model.set_current_time(7.5);
    CHECK_CLOSE(eval.evaluate(expr_id), 1.5, 1e-10, "scale_factor(7.5) = 1.5 (interpolated)");

    model.set_current_time(50.0);
    CHECK_CLOSE(eval.evaluate(expr_id), 2.0, 1e-10, "scale_factor(50) = 2.0");

    // Beyond endpoints: constant extrapolation
    model.set_current_time(100.0);
    CHECK_CLOSE(eval.evaluate(expr_id), 2.0, 1e-10, "scale_factor(100) = 2.0 (extrapolated)");

    model.set_current_time(-5.0);
    CHECK_CLOSE(eval.evaluate(expr_id), 1.0, 1e-10, "scale_factor(-5) = 1.0 (extrapolated)");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test: TFUN survives clone (deep copy)
// ═══════════════════════════════════════════════════════════════════════════════

int test_tfun_clone() {
    auto model = bngsim::NetworkModel::from_net(data_path("tfun_time_indexed.net"));
    CHECK(model.n_table_functions() == 1, "Original has 1 TFUN");

    auto clone = model.clone();
    CHECK(clone.n_table_functions() == 1, "Clone has 1 TFUN");
    CHECK(clone.table_function_names()[0] == "cumNcases", "Clone TFUN name");

    // Simulate the clone — should work independently
    bngsim::CvodeSimulator sim(clone);
    bngsim::TimeSpec times{0.0, 5.0, 51};
    auto result = sim.run(times);

    CHECK(result.n_times() == 51, "Clone simulation produced 51 points");
    double B_end = result.species_data()[(result.n_times() - 1) * 2 + 1];
    CHECK(B_end > 0.0, "Clone: B should be > 0 after simulation");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Session 12: Function composition, && operator, empty groups
// ═══════════════════════════════════════════════════════════════════════════════

int test_func_composition() {
    // Tests three fixes at once:
    //   1. Function composition: -1*fRate0() where fRate0 is another function
    //   2. C-style logical operators: && → and in if() conditions
    //   3. Model loads and runs ODE without errors

    auto model = bngsim::NetworkModel::from_net(data_path("func_composition.net"));

    CHECK(model.n_species() == 3, "Expected 3 species");
    CHECK(model.n_reactions() == 3, "Expected 3 reactions");
    CHECK(model.n_functions() == 4, "Expected 4 functions (including composed)");

    // Run ODE simulation
    bngsim::CvodeSimulator sim(model);
    bngsim::TimeSpec times{0.0, 1.0, 11};
    auto result = sim.run(times);

    CHECK(result.n_times() == 11, "Expected 11 time points");

    // fRate0 = k1 * A_tot = 0.1 * 100 = 10 at t=0
    // _rateLaw1 = -1 * fRate0 = -10 (produces A, so source rate = |rate| = 10)
    // Reaction 1: A→B with rate fRate0 (rate = 10 at t=0)
    // Reaction 2: 0→A with rate _rateLaw1 (= -(-10) = +10... but it's Functional)
    // So at t=0 there is nonzero flow — model runs without NaN.

    // Verify no NaN/Inf in output
    for (int i = 0; i < result.n_times() * result.n_species(); ++i) {
        CHECK(!std::isnan(result.species_data()[i]), "No NaN in species data");
        CHECK(!std::isinf(result.species_data()[i]), "No Inf in species data");
    }

    // Verify fRate_cond works (uses && operator):
    // fRate_cond = if((A_tot>=0 && A_tot<=200), k2*C_tot, 0)
    // At t=0: A_tot=100 ∈ [0,200], so fRate_cond = 0.05*50 = 2.5
    // This feeds reaction 3: 0→C, which means C should grow
    double C_end = result.species_data()[(result.n_times() - 1) * 3 + 2];
    CHECK(C_end > 50.0, "C should grow (fRate_cond with && operator is working)");

    // Clone also works with composed functions
    auto clone = model.clone();
    CHECK(clone.n_functions() == 4, "Clone has 4 functions");
    bngsim::CvodeSimulator sim2(clone);
    auto result2 = sim2.run(times);
    CHECK(result2.n_times() == 11, "Clone simulation works");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Session 16: ExprTk case-sensitivity regression test
// ═══════════════════════════════════════════════════════════════════════════════

int test_case_sensitivity() {
    // Tests that ExprTk treats k3 and K3 as distinct parameters.
    // Before the fix (exprtk_disable_caseinsensitivity), ExprTk lowered
    // all identifiers, so k3=0.025 and K3=15.0 collapsed into one variable.
    // The Kholodenko_2000 MAPK model triggered this: 600× error in rates.
    // See bngsim/dev/investigations/KHOLODENKO_BUG_REPORT.md.

    auto model = bngsim::NetworkModel::from_net(data_path("case_sensitivity.net"));

    // Verify parameters loaded with correct distinct values
    CHECK_CLOSE(model.get_param("k3"), 0.025, 1e-15, "k3 should be 0.025");
    CHECK_CLOSE(model.get_param("K3"), 15.0, 1e-15, "K3 should be 15.0");
    CHECK_CLOSE(model.get_param("k4"), 0.025, 1e-15, "k4 should be 0.025");
    CHECK_CLOSE(model.get_param("K4"), 15.0, 1e-15, "K4 should be 15.0");

    // Run ODE — the key test is that k3 and K3 are distinct values.
    // With case-insensitive bug: K3=k3=0.025, denominator ≈ 0.025+S2 (tiny)
    //   → rate is ~100× higher → P grows enormously fast
    // With fix: K3=15.0, denominator ≈ 15+50 = 65 → rate is moderate
    bngsim::CvodeSimulator sim(model);
    bngsim::TimeSpec times{0.0, 10.0, 11};
    auto result = sim.run(times);

    // At t=10, S1 should still have substantial concentration left
    // because the rate (k3*S1)/(K3+S2) with K3=15 is moderate.
    // With the bug (K3=0.025), the denominator would be tiny,
    // making the rate enormous → S1 would be depleted almost instantly.
    double S1_end = result.species_data()[(result.n_times() - 1) * 3 + 0];
    double S2_end = result.species_data()[(result.n_times() - 1) * 3 + 1];

    // Correct behavior: S1 and S2 decrease moderately
    CHECK(S1_end > 1.0, "S1(10) should be > 1 (moderate rate with K3=15)");
    CHECK(S2_end > 1.0, "S2(10) should be > 1 (moderate rate with K4=15)");

    // Bug behavior would have S1 ≈ 0, S2 ≈ 0 by t=10 (rate ≈ 100× too fast)
    // This is the key discrimination: case-sensitive → moderate rates

    // Verify no NaN/Inf
    for (int i = 0; i < result.n_times() * result.n_species(); ++i) {
        CHECK(!std::isnan(result.species_data()[i]), "No NaN in species data");
        CHECK(!std::isinf(result.species_data()[i]), "No Inf in species data");
    }

    // Clone preserves case-sensitive params
    auto clone = model.clone();
    CHECK_CLOSE(clone.get_param("k3"), 0.025, 1e-15, "Clone: k3 should be 0.025");
    CHECK_CLOSE(clone.get_param("K3"), 15.0, 1e-15, "Clone: K3 should be 15.0");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Session 18: Graph coloring for sparse Jacobian (Curtis-Powell-Reid)
// ═══════════════════════════════════════════════════════════════════════════════

int test_graph_coloring() {
    // Tests graph coloring on a model large enough to trigger sparse Jacobian.
    // Uses the reversible binding model (3 species) to test basic coloring,
    // and verifies that coloring data is populated and valid.

    // 1. Coloring is lazy: absent until asked for, then valid.
    {
        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));

        // build() does not color (GH #29) — only the sparse colored-FD callback
        // consumes it, so nothing is computed until ensure_jacobian_coloring().
        CHECK(!model.jacobian_sparsity().has_coloring(),
              "build() leaves the pattern uncolored");

        const auto& sp = model.ensure_jacobian_coloring();
        CHECK(sp.n == 3, "Reversible model has 3 species");
        CHECK(sp.nnz > 0, "Sparsity pattern should have nonzeros");

        // Any pattern with a structural nonzero colors, at any density: a fully
        // dense one just degenerates to one column per color.
        CHECK(sp.has_coloring(), "Pattern with nonzeros is colored on demand");
        CHECK(sp.n_colors > 0, "n_colors should be positive");
        CHECK(sp.n_colors <= sp.n, "n_colors <= n_species");
        CHECK(static_cast<int>(sp.colors.size()) == sp.n,
              "colors vector size == n_species");
        CHECK(static_cast<int>(sp.color_groups.size()) == sp.n_colors,
              "color_groups size == n_colors");

        // Verify all columns are assigned valid colors
        for (int j = 0; j < sp.n; ++j) {
            CHECK(sp.colors[j] >= 0 && sp.colors[j] < sp.n_colors,
                  "Color in valid range for column " + std::to_string(j));
        }

        // Verify coloring validity: no two same-color columns share a row
        for (int c = 0; c < sp.n_colors; ++c) {
            const auto& group = sp.color_groups[c];
            // Collect all rows covered by this color group
            std::vector<bool> row_used(sp.n, false);
            for (int j : group) {
                for (int64_t k = sp.col_ptrs[j]; k < sp.col_ptrs[j + 1]; ++k) {
                    int row = static_cast<int>(sp.row_indices[k]);
                    CHECK(!row_used[row],
                          "Color " + std::to_string(c) + ": row " +
                          std::to_string(row) + " used by multiple columns");
                    row_used[row] = true;
                }
            }
        }

        // Idempotent: a second call returns the same materialized coloring.
        CHECK(model.ensure_jacobian_coloring().n_colors == sp.n_colors,
              "ensure_jacobian_coloring is idempotent");

        // Simulate with ODE — should produce same results as before
        // (graph coloring doesn't affect small models using dense solver,
        //  but the code path is exercised if KLU is available and N >= 50).
        bngsim::CvodeSimulator sim(model);
        bngsim::TimeSpec times{0.0, 1000.0, 11};
        auto result = sim.run(times);

        int last = result.n_times() - 1;
        double A_eq = result.species_data()[last * 3 + 0];
        double C_eq = result.species_data()[last * 3 + 2];
        CHECK_CLOSE(A_eq + C_eq, 100.0, 1e-3, "Conservation A + C = 100 (with coloring)");
    }

    // 2. Clone shares the coloring — including one materialized only by the clone
    {
        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        auto clone = model.clone();

        // Neither has colored yet; the clone triggers the shared compute, and
        // the original sees it without asking (same SharedModelData).
        const auto& sp_clone = clone.ensure_jacobian_coloring();
        const auto& sp_orig = model.jacobian_sparsity();

        CHECK(sp_clone.n == sp_orig.n, "Clone n matches");
        CHECK(sp_clone.nnz == sp_orig.nnz, "Clone nnz matches");
        CHECK(sp_orig.has_coloring(), "Coloring materialized by the clone is shared");
        CHECK(sp_clone.n_colors == sp_orig.n_colors, "Clone n_colors matches");
        CHECK(sp_clone.colors == sp_orig.colors, "Clone colors vector matches");

        // Simulate clone — independent from original
        bngsim::CvodeSimulator sim(clone);
        bngsim::TimeSpec times{0.0, 100.0, 11};
        auto result = sim.run(times);
        CHECK(result.n_times() == 11, "Clone ODE simulation succeeded");
    }

    // 3. Verify the func_composition model (has Functional rate laws → denser Jacobian)
    {
        auto model = bngsim::NetworkModel::from_net(data_path("func_composition.net"));
        const auto& sp = model.ensure_jacobian_coloring();
        CHECK(sp.n == 3, "func_composition has 3 species");

        // Functional rate laws conservatively mark every species as a
        // dependency, which densifies the pattern. Coloring no longer has a
        // density ceiling (GH #29), so these are colored like any other — the
        // denser the pattern the closer n_colors gets to n, until a fully dense
        // one degenerates to one column per color (plain FD). That degenerate
        // case is exactly what force_sparse_linear_solver needs to fill the CSC
        // matrix on small functional models; python/tests/
        // test_force_sparse_linear_solver.py drives it end-to-end.
        CHECK(sp.has_coloring(), "Functional-rate-law pattern is colored on demand");
        CHECK(sp.n_colors <= sp.n, "n_colors <= n_species however dense");

        // ... and the model should still load and simulate correctly
        bngsim::CvodeSimulator sim(model);
        bngsim::TimeSpec times{0.0, 1.0, 11};
        auto result = sim.run(times);

        for (int i = 0; i < result.n_times() * result.n_species(); ++i) {
            CHECK(!std::isnan(result.species_data()[i]), "No NaN with func coloring");
            CHECK(!std::isinf(result.species_data()[i]), "No Inf with func coloring");
        }
    }

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Session 19: Analytical Jacobian for Elementary mass-action models
// ═══════════════════════════════════════════════════════════════════════════════

int test_analytical_jacobian() {
    // Tests that analytical Jacobian data is pre-computed for all-Elementary
    // models and not for models with Functional rate laws.

    // 1. All-Elementary model: analytical Jacobian should be available
    {
        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        const auto& ajd = model.analytical_jacobian();

        CHECK(ajd.available, "Analytical Jacobian should be available for all-Elementary model");
        CHECK(ajd.reactions.size() == static_cast<size_t>(model.n_reactions()),
              "One ReactionTerms per reaction");

        // Verify reaction terms are populated
        // Reaction 0: A + B → C (kf=0.001)
        //   reactants: A (idx 0, mult 1), B (idx 1, mult 1)
        //   affected: A(-1), B(-1), C(+1) → 3 affected species
        const auto& rxn0 = ajd.reactions[0];
        CHECK(rxn0.reactants.size() == 2, "Rxn 0 has 2 unique reactant species");
        CHECK(rxn0.rate_param_idx0 >= 0, "Rxn 0 has valid rate param");

        // ODE simulation should produce identical results to before
        // (the analytical Jacobian is exact — no approximation error)
        bngsim::CvodeSimulator sim(model);
        bngsim::TimeSpec times{0.0, 1000.0, 101};
        auto result = sim.run(times);

        int last = result.n_times() - 1;
        double A_eq = result.species_data()[last * 3 + 0];
        double C_eq = result.species_data()[last * 3 + 2];
        CHECK_CLOSE(A_eq + C_eq, 100.0, 1e-3, "Conservation A + C = 100 (analytical Jac)");

        double B_eq = result.species_data()[last * 3 + 1];
        CHECK_CLOSE(B_eq + C_eq, 50.0, 1e-3, "Conservation B + C = 50 (analytical Jac)");

        // No NaN/Inf
        for (int i = 0; i < result.n_times() * result.n_species(); ++i) {
            CHECK(!std::isnan(result.species_data()[i]), "No NaN with analytical Jac");
            CHECK(!std::isinf(result.species_data()[i]), "No Inf with analytical Jac");
        }
    }

    // 2. Simple decay: unimolecular reaction (no "others")
    {
        auto model = bngsim::NetworkModel::from_net(data_path("simple_decay.net"));
        const auto& ajd = model.analytical_jacobian();

        CHECK(ajd.available, "Analytical Jac available for simple_decay");
        CHECK(ajd.reactions.size() == 1, "1 reaction");

        // A → B with rate k1*A
        // ∂v/∂A = k1, J[A][A] = -k1, J[B][A] = +k1
        const auto& rxn = ajd.reactions[0];
        CHECK(rxn.reactants.size() == 1, "1 unique reactant (A)");
        CHECK(rxn.reactants[0].multiplicity == 1, "A appears once");
        CHECK(rxn.reactants[0].others.empty(), "No other reactants (unimolecular)");

        // Simulation should match analytical: A(t) = 100*exp(-0.1*t)
        bngsim::CvodeSimulator sim(model);
        bngsim::TimeSpec times{0.0, 50.0, 51};
        auto result = sim.run(times);

        for (int i = 0; i < result.n_times(); ++i) {
            double t = result.time()[i];
            double A_exact = 100.0 * std::exp(-0.1 * t);
            double A_sim = result.species_data()[i * 2 + 0];
            CHECK_CLOSE(A_sim, A_exact, 1e-4,
                        "A(" + std::to_string(t) + ") analytical Jac");
        }
    }

    // 3. Homodimer model: A + A → B (stat_factor = 0.5, multiplicity = 2)
    {
        auto model = bngsim::NetworkModel::from_net(data_path("homodimer_ssa.net"));
        const auto& ajd = model.analytical_jacobian();

        CHECK(ajd.available, "Analytical Jac available for homodimer");
        // A+A→B: ∂v/∂A = 0.5*k*2*A = k*A (multiplicity 2, sf 0.5)
        const auto& rxn = ajd.reactions[0];
        CHECK(rxn.reactants.size() == 1, "1 unique reactant (A appears twice)");
        CHECK(rxn.reactants[0].multiplicity == 2, "A multiplicity is 2");
        CHECK(rxn.reactants[0].others.empty(), "No other species");
    }

    // 4. Functional model: analytical structure is built (GH #76), but the
    //    Jacobian is not COMPLETE until the symbolic Functional derivative terms
    //    are attached (opt-in, via the Python attach_functional_jacobian driver),
    //    which does not happen in this pure-C++ path.
    {
        auto model = bngsim::NetworkModel::from_net(data_path("func_composition.net"));
        const auto& ajd = model.analytical_jacobian();

        CHECK(ajd.available,
              "Analytical Jac structure available for Functional model (GH #76)");
        CHECK(ajd.n_functional > 0, "Functional reactions are counted (GH #76)");
        CHECK(!model.analytical_jacobian_complete(),
              "Analytical Jac NOT complete until Functional terms are attached");
    }

    // 5. MM model: closed-form analytical Jacobian (GH #76 task 3). MM reactions
    //    are now analytically covered (kcat·E·sFree/(Km+sFree), tQSSA), so the
    //    model's analytical Jacobian is available + complete, and
    //    fill_dense_analytical_jacobian must match central FD of the engine RHS.
    {
        auto model = bngsim::NetworkModel::from_net(data_path("mm_tqssa.net"));
        const auto& ajd = model.analytical_jacobian();

        CHECK(ajd.available, "Analytical Jac available for MM model (GH #76 task 3)");
        CHECK(ajd.mm_reactions.size() == 1, "One MM closed-form term built");
        CHECK(model.analytical_jacobian_complete(), "MM analytical Jacobian complete");

        // fill_dense vs central FD at several states spanning E≷S and a tiny
        // substrate. Note this comparison cannot see GH #93 on its own: before
        // that fix compute_derivs clamped and the Jacobian guarded, so the two
        // agreed on 0 below zero and agreed with each other. See
        // test_mm_tqssa_negative_substrate for the check that does see it.
        int ns = model.n_species();
        std::vector<std::vector<double>> states = {
            {10.0, 100.0, 0.0},   // initial (E<S)
            {80.0, 30.0, 12.0},   // E>S
            {5.0, 5.0, 50.0},     // E≈S
            {0.3, 0.05, 1.0},     // tiny substrate (near clamp)
        };
        std::vector<double> Ja(static_cast<size_t>(ns) * ns), fp(ns), fm(ns);
        double maxrel = 0.0;
        for (const auto& y : states) {
            model.fill_dense_analytical_jacobian(0.0, y.data(), Ja.data());
            for (int j = 0; j < ns; ++j) {
                double h = 1e-6 * std::max(std::abs(y[j]), 1.0);
                auto yp = y, ym = y;
                yp[j] += h;
                ym[j] -= h;
                model.compute_derivs(0.0, yp.data(), fp.data());
                model.compute_derivs(0.0, ym.data(), fm.data());
                for (int i = 0; i < ns; ++i) {
                    double fd = (fp[i] - fm[i]) / (2.0 * h);
                    double an = Ja[static_cast<size_t>(j) * ns + i];
                    double denom = std::max(std::max(std::abs(fd), std::abs(an)), 1e-6);
                    maxrel = std::max(maxrel, std::abs(fd - an) / denom);
                }
            }
        }
        CHECK(maxrel < 1e-5,
              "MM analytical Jac matches FD across states (max_rel=" + std::to_string(maxrel) + ")");
    }

    // 6. Clone preserves analytical Jac
    {
        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        auto clone = model.clone();
        const auto& ajd_orig = model.analytical_jacobian();
        const auto& ajd_clone = clone.analytical_jacobian();

        CHECK(ajd_clone.available == ajd_orig.available, "Clone preserves availability");
        CHECK(ajd_clone.reactions.size() == ajd_orig.reactions.size(),
              "Clone preserves reaction count");
    }

    // 7. Per-observable .net path (GH #76 task 2): a Functional rate with a
    //    species factor, rate = fr()*A*B with fr() = k1*Atot and Atot = A + 3*C.
    //    The product rule + observable-group chain rule must reproduce the engine
    //    RHS derivative exactly (validated here against central FD), and a wrong
    //    derivative must be rejected by the self-check.
    {
        auto model = bngsim::NetworkModel::from_net(data_path("per_observable_jac.net"));
        int atot = -1;
        auto onames = model.observable_names();
        for (int i = 0; i < static_cast<int>(onames.size()); ++i)
            if (onames[i] == "Atot")
                atot = i;
        CHECK(atot >= 0, "Atot observable found");

        bngsim::FunctionalJacobianInput in;
        in.rxn_idx = 0; // A+B -> C (functional, per-observable)
        in.per_observable = true;
        in.deriv_terms = {{atot, "k1"}}; // ∂fr/∂Atot = k1
        bool ok = model.set_functional_jacobian({in});
        CHECK(ok, "Per-observable Jacobian attaches + passes self-check");
        CHECK(model.analytical_jacobian_complete(),
              "Analytical Jac complete after per-observable attach");

        // fill_dense_analytical_jacobian vs central FD of the engine RHS at a
        // probe state away from the initial point.
        int ns = model.n_species();
        std::vector<double> y = {37.0, 21.0, 14.0};
        std::vector<double> Ja(static_cast<size_t>(ns) * ns);
        model.fill_dense_analytical_jacobian(0.0, y.data(), Ja.data());
        std::vector<double> fp(ns), fm(ns);
        double maxrel = 0.0;
        for (int j = 0; j < ns; ++j) {
            double h = 1e-6 * std::max(std::abs(y[j]), 1.0);
            auto yp = y, ym = y;
            yp[j] += h;
            ym[j] -= h;
            model.compute_derivs(0.0, yp.data(), fp.data());
            model.compute_derivs(0.0, ym.data(), fm.data());
            for (int i = 0; i < ns; ++i) {
                double fd = (fp[i] - fm[i]) / (2.0 * h);
                double an = Ja[static_cast<size_t>(j) * ns + i];
                double denom = std::max(std::max(std::abs(fd), std::abs(an)), 1e-6);
                maxrel = std::max(maxrel, std::abs(fd - an) / denom);
            }
        }
        CHECK(maxrel < 1e-5,
              "Per-observable analytical Jac matches FD (max_rel=" + std::to_string(maxrel) + ")");

        // A 2x-wrong ∂fr/∂Atot must be caught by the self-check (→ FD fallback).
        auto model2 = bngsim::NetworkModel::from_net(data_path("per_observable_jac.net"));
        bngsim::FunctionalJacobianInput bad;
        bad.rxn_idx = 0;
        bad.per_observable = true;
        bad.deriv_terms = {{atot, "2.0*k1"}};
        CHECK(!model2.set_functional_jacobian({bad}),
              "Corrupted per-observable derivative rejected by self-check");

        // Issue #534: the verdict is recorded on the instance — the self-check's
        // mismatch names the probe, the entry and both values — a success leaves
        // it empty, a bad reaction index is named as such, and a clone carries it.
        {
            using Kind = bngsim::FunctionalJacobianDecline::Kind;
            const auto &why = model2.last_functional_jacobian_decline();
            CHECK(why.kind == Kind::FdMismatch, "Rejection recorded as an FD mismatch");
            CHECK(std::string(why.kind_name()) == "fd_mismatch", "kind_name spells the kind");
            CHECK(why.probe >= 0 && why.row >= 0 && why.row < ns && why.col >= 0 && why.col < ns,
                  "Mismatch names the probe and the entry");
            CHECK(std::isfinite(why.analytical) && std::isfinite(why.finite_difference) &&
                      why.analytical != why.finite_difference,
                  "Mismatch carries both values");
            CHECK(model.last_functional_jacobian_decline().kind == Kind::None,
                  "A successful attach records no decline");
            bngsim::FunctionalJacobianInput stray = in;
            stray.rxn_idx = 99;
            CHECK(!model2.set_functional_jacobian({stray}), "Bad reaction index rejected");
            CHECK(model2.last_functional_jacobian_decline().kind == Kind::BadReactionIndex &&
                      model2.last_functional_jacobian_decline().rxn_idx == 99,
                  "Bad reaction index is named");
            CHECK(model2.clone().last_functional_jacobian_decline().kind == Kind::BadReactionIndex,
                  "Clone carries the verdict");
        }

        // Clone recompiles the per-observable derivative ids and stays complete.
        auto clone = model.clone();
        CHECK(clone.analytical_jacobian_complete(),
              "Clone preserves per-observable analytical Jac completeness");
        std::vector<double> Jc(static_cast<size_t>(ns) * ns);
        clone.fill_dense_analytical_jacobian(0.0, y.data(), Jc.data());
        double clone_diff = 0.0;
        for (size_t i = 0; i < Ja.size(); ++i)
            clone_diff = std::max(clone_diff, std::abs(Ja[i] - Jc[i]));
        CHECK(clone_diff < 1e-12, "Clone reproduces the per-observable Jacobian");
    }

    return 0;
}

// ─── test_jacobian_strategy — Jacobian strategy flag (Session 20) ────────────
//
// Tests the jacobian="auto"|"analytical"|"fd" option on SolverOptions.

int test_jacobian_strategy() {
    bngsim::TimeSpec times;
    times.t_start = 0.0;
    times.t_end = 10.0;
    times.n_points = 11;

    // 1. Default is "auto"
    {
        bngsim::SolverOptions opts;
        CHECK(opts.jacobian == "auto", "Default jacobian is 'auto'");
    }

    // 2. jacobian="fd" forces CVODE DQ (baseline) — should work on any model
    {
        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        bngsim::CvodeSimulator sim(model);

        bngsim::SolverOptions opts;
        opts.jacobian = "fd";
        auto result = sim.run(times, opts);
        CHECK(result.solver_stats().n_steps > 0, "DQ Jacobian ran successfully");
    }

    // 3. jacobian="analytical" works on all-Elementary model
    {
        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        const auto& ajd = model.analytical_jacobian();
        CHECK(ajd.available, "Analytical Jac available for Elementary model");

        bngsim::CvodeSimulator sim(model);

        bngsim::SolverOptions opts;
        opts.jacobian = "analytical";
        auto result = sim.run(times, opts);
        CHECK(result.solver_stats().n_steps > 0, "Analytical Jacobian ran successfully");
    }

    // 4. jacobian="analytical" and jacobian="fd" give same trajectory
    {
        auto model_aj = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        auto model_dq = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));

        bngsim::SolverOptions opts_aj;
        opts_aj.jacobian = "analytical";
        bngsim::SolverOptions opts_dq;
        opts_dq.jacobian = "fd";

        bngsim::CvodeSimulator sim_aj(model_aj);
        auto result_aj = sim_aj.run(times, opts_aj);

        bngsim::CvodeSimulator sim_dq(model_dq);
        auto result_dq = sim_dq.run(times, opts_dq);

        // Compare final species values — should match to ~1e-6
        const auto& sp_aj = result_aj.species_data();
        const auto& sp_dq = result_dq.species_data();
        int ns = result_aj.n_species();
        int nt = result_aj.n_times();
        double max_diff = 0.0;
        for (int i = 0; i < nt * ns; ++i) {
            double diff = std::abs(sp_aj[i] - sp_dq[i]);
            double scale = std::max(1.0, std::abs(sp_dq[i]));
            max_diff = std::max(max_diff, diff / scale);
        }
        CHECK(max_diff < 1e-6, "Analytical vs DQ trajectories match (max_rel_diff=" +
              std::to_string(max_diff) + ")");
    }

    // 5. jacobian="invalid" throws
    {
        auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
        bngsim::CvodeSimulator sim(model);

        bngsim::SolverOptions opts;
        opts.jacobian = "invalid_value";
        bool threw = false;
        try {
            sim.run(times, opts);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "Invalid jacobian option throws runtime_error");
    }

    // 6. jacobian="analytical" on a Functional model WITHOUT attached terms throws
    {
        // func_composition.net has Functional rate laws; the symbolic Functional
        // Jacobian terms are not attached in this pure-C++ path, so the analytical
        // Jacobian is not COMPLETE and an explicit jacobian="analytical" request
        // must fail fast (GH #76).
        auto model = bngsim::NetworkModel::from_net(data_path("func_composition.net"));
        CHECK(!model.analytical_jacobian_complete(),
              "Analytical Jac NOT complete for Functional model without attached terms");

        bngsim::CvodeSimulator sim(model);

        bngsim::SolverOptions opts;
        opts.jacobian = "analytical";
        bool threw = false;
        try {
            sim.run(times, opts);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "jacobian='analytical' on Functional model throws");
    }

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Session 66: Event support — bolus dose via ModelBuilder + CVODE rootfinding
// ═══════════════════════════════════════════════════════════════════════════════

#include <bngsim/model_builder.hpp>

// ═══════════════════════════════════════════════════════════════════════════════
// Regression: issue #626 — clone() re-derives in dependency order
// ═══════════════════════════════════════════════════════════════════════════════

int test_clone_rederives_in_dependency_order() {
    // The #568 chain, declared in REVERSE: bb = a*3 before a = base*2.
    bngsim::ModelBuilder b;
    b.add_parameter("base", 1.0);
    b.add_parameter("bb", 6.0, "a*3", true);
    int a_idx = b.add_parameter("a", 2.0, "base*2", true);
    int s_idx = b.add_species("S", 1.0);
    b.add_reaction({s_idx}, {}, bngsim::RateLawType::Elementary, "bb");
    auto model = b.build();

    // Reproduce a probe's held window (residual_dtstar,
    // apply_event_sensitivity_jump, SteadyStateRhs::sync_params): perturb `a`
    // in place and carry it into its dependents while holding `a` itself.
    auto &params = const_cast<std::vector<bngsim::Parameter> &>(model.parameters());
    params[a_idx].value = 7.0;
    model.refresh_derived_params(a_idx);
    CHECK_CLOSE(model.get_param("bb"), 21.0, 1e-12, "held window: bb read the probe");

    // Cloning here must land the copy on the expression fixed point. A
    // declaration-order pass re-derives bb (from the probe a = 7 → 21) before
    // re-deriving a (→ 2), leaving the mixed {a: 2, bb: 21}.
    auto clone = model.clone();
    CHECK_CLOSE(clone.get_param("a"), 2.0, 1e-12, "clone: a re-derived");
    CHECK_CLOSE(clone.get_param("bb"), 6.0, 1e-12,
                "clone: bb must read the re-derived a, not the probe value");

    // And the clone still propagates a write through the whole chain.
    clone.set_param("base", 5.0);
    CHECK_CLOSE(clone.get_param("a"), 10.0, 1e-12, "clone set_param: a");
    CHECK_CLOSE(clone.get_param("bb"), 30.0, 1e-12, "clone set_param: bb");
    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Regression: issue #569 — the SSA stuck fast-forward records expressions
// ═══════════════════════════════════════════════════════════════════════════════

// setenv/unsetenv are POSIX; MSVC spells the same thing _putenv_s.
static void set_test_env(const char *key, const char *val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val)
        setenv(key, val, 1);
    else
        unsetenv(key);
#endif
}

int test_ssa_stuck_records_expressions() {
    // A -> B with nothing to run it backwards: once the last A is consumed the
    // total propensity is 0 and the SSA fast-forwards every remaining sample at
    // the frozen state. Those rows must carry the function's value —
    // `expressions_` is zero-filled by set_expression_names(), so a row nobody
    // wrote reads back as 0.0, and for `fA = Atot + 100` that is a value the
    // model cannot produce at all.
    //
    // Two legs, because the omission sat in BOTH fast-forward branches. Leg A
    // pins the interpreted loop's "truly stuck" path. Leg B asks for the
    // in-process cc backend, which reaches the GH #190 recompute-all fast loop
    // on POSIX with a C compiler and falls back to interpreted elsewhere — so
    // its leg label is the backend the run actually reports.
    auto build_model = []() {
        bngsim::ModelBuilder b;
        b.add_parameter("k1", 2.0);
        int a = b.add_species("A", 5.0);
        int bb = b.add_species("B", 0.0);
        b.add_observable("Atot", {{a, 1.0}});
        b.add_observable("Btot", {{bb, 1.0}});
        b.add_function("fA", "Atot + 100");
        b.add_reaction({a}, {bb}, bngsim::RateLawType::Elementary, "k1");
        return b.build();
    };

    // Every row whose A has reached 0 is a fast-forwarded row. fA is identically
    // 100 there, which is what the ODE engine reports for the same model.
    auto check_frozen = [](const bngsim::Result &r, const std::string &leg) -> int {
        const auto &sp = r.species_data();
        const auto &ex = r.expression_data();
        const int ns = r.n_species();
        const int ne = r.n_expressions();
        CHECK(ne == 1, leg + ": expected exactly one expression column");
        int frozen = 0;
        for (int t = 0; t < r.n_times(); ++t) {
            if (sp[t * ns + 0] != 0.0)
                continue; // A still present — an ordinary recording site
            ++frozen;
            CHECK_CLOSE(ex[t * ne + 0], 100.0, 1e-12,
                        leg + ": fast-forwarded row must report fA = 100, not the zero-fill");
        }
        CHECK(frozen > 0, leg + ": A should be exhausted well before t=10 at k1=2");
        return 0;
    };

    // ── Leg A: the interpreted loop's "truly stuck" branch ───────────────────
    set_test_env("BNGSIM_SSA_NO_CODEGEN", "1");
    set_test_env("BNGSIM_SSA_PROP_CC", nullptr);
    set_test_env("BNGSIM_SSA_RECOMPUTE_ALL", nullptr);
    {
        auto model = build_model();
        bngsim::SsaSimulator sim(model);
        auto r = sim.run(bngsim::TimeSpec{0.0, 10.0, 11}, 7);
        CHECK(r.ssa_diagnostics().propensity_backend == "interpreted",
              "leg A should pin the interpreted propensity path");
        int rc = check_frozen(r, "interpreted");
        if (rc)
            return rc;
    }

    // ── Leg B: the GH #190 fast loop, where the host can reach it ────────────
    set_test_env("BNGSIM_SSA_NO_CODEGEN", nullptr);
    set_test_env("BNGSIM_SSA_PROP_CC", "1");
    set_test_env("BNGSIM_SSA_RECOMPUTE_ALL", "1");
    {
        auto model = build_model();
        bngsim::SsaSimulator sim(model);
        auto r = sim.run(bngsim::TimeSpec{0.0, 10.0, 11}, 7);
        int rc = check_frozen(r, r.ssa_diagnostics().propensity_backend);
        if (rc)
            return rc;
    }
    set_test_env("BNGSIM_SSA_PROP_CC", nullptr);
    set_test_env("BNGSIM_SSA_RECOMPUTE_ALL", nullptr);
    return 0;
}

int test_event_bolus_dose() {
    // Model: S decays exponentially, dS/dt = -k*S, S(0) = 100, k = 0.1
    // Event: at time() >= 10, set S = S + 50  (bolus dose)
    //
    // Expected behavior:
    //   t < 10:  S(t) = 100*exp(-0.1*t)
    //   t = 10:  S(10⁻) = 100*exp(-1) ≈ 36.788
    //            S(10⁺) = 36.788 + 50 = 86.788 (event fires)
    //   t > 10:  S(t) = 86.788*exp(-0.1*(t-10))

    bngsim::ModelBuilder b;
    b.add_parameter("k", 0.1);
    int s_idx = b.add_species("S", 100.0);

    // dS/dt = -k*S as elementary rate law: S → ∅ with rate k
    b.add_reaction({s_idx}, {}, bngsim::RateLawType::Elementary, "k");

    // Event: trigger = "time() >= 10", assignment = S := S + 50
    // Assignment expression "S + 50" reads the species concentration
    // (registered as ExprTk variable during event compilation step 8b)
    b.add_event("dose", "time() >= 10", {{s_idx, "S + 50"}});

    auto model = b.build();

    CHECK(model.n_events() == 1, "Model should have 1 event");
    CHECK(model.n_species() == 1, "Model should have 1 species");

    bngsim::CvodeSimulator sim(model);
    bngsim::TimeSpec times{0.0, 20.0, 201};
    auto result = sim.run(times);

    CHECK(result.n_times() == 201, "Expected 201 time points");

    // Before event (t=5): S ≈ 100*exp(-0.5) ≈ 60.65
    // Find index closest to t=5
    double S_5 = result.species_data()[50 * 1 + 0];  // t=5 is at index 50
    double S_5_expected = 100.0 * std::exp(-0.1 * 5.0);
    CHECK_CLOSE(S_5, S_5_expected, 0.5,
                "S(5) before event should be ~60.65");

    // After event (t=10.1): should be ~86.788 * exp(-0.01) ≈ 85.9
    // More precisely, check that S increased around t=10
    // Find S just before and just after t=10
    double S_before_event = -1, S_after_event = -1;
    for (int i = 0; i < result.n_times() - 1; ++i) {
        double t = result.time()[i];
        double t_next = result.time()[i + 1];
        if (t < 10.0 && t_next >= 10.0) {
            S_before_event = result.species_data()[i * 1 + 0];
            S_after_event = result.species_data()[(i + 1) * 1 + 0];
            break;
        }
    }

    CHECK(S_before_event > 0, "Found S before event");
    CHECK(S_after_event > 0, "Found S after event");

    // S should jump UP after the event (bolus adds 50)
    // Before: ~36.8, After: should be near 86.8 (then decays slightly to output point)
    CHECK(S_after_event > S_before_event,
          "S should increase after event (bolus dose)");
    CHECK(S_after_event > 70.0,
          "S after event should be > 70 (bolus adds 50 to ~37)");

    // At t=20: S ≈ 86.788 * exp(-0.1*10) ≈ 86.788 * 0.3679 ≈ 31.93
    double S_20 = result.species_data()[(result.n_times() - 1) * 1 + 0];
    double S_post_event = 100.0 * std::exp(-1.0) + 50.0;  // value right after event
    double S_20_expected = S_post_event * std::exp(-0.1 * 10.0);
    CHECK_CLOSE(S_20, S_20_expected, 1.0,
                "S(20) should be ~31.9 (decayed from bolus)");

    // Key test: S(20) should be MUCH higher than without event
    // Without event: S(20) = 100*exp(-2) ≈ 13.5
    double S_20_no_event = 100.0 * std::exp(-2.0);
    CHECK(S_20 > S_20_no_event * 1.5,
          "S(20) with event should be much higher than without event");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Session 65: Model validation on construction (P9)
// ═══════════════════════════════════════════════════════════════════════════════

int test_validate_duplicate_species() {
    bngsim::ModelBuilder b;
    b.add_parameter("k", 0.1);
    b.add_species("A", 10.0);
    b.add_species("A", 20.0);  // duplicate!
    b.add_reaction({0}, {1}, bngsim::RateLawType::Elementary, "k");
    bool threw = false;
    try { b.build(); } catch (const std::runtime_error& e) {
        std::string msg = e.what();
        threw = msg.find("duplicate species") != std::string::npos;
    }
    CHECK(threw, "Duplicate species name should throw with 'duplicate species'");
    return 0;
}

int test_validate_duplicate_params() {
    bngsim::ModelBuilder b;
    b.add_parameter("k", 0.1);
    b.add_parameter("k", 0.2);  // duplicate!
    b.add_species("A", 10.0);
    b.add_species("B", 0.0);
    b.add_reaction({0}, {1}, bngsim::RateLawType::Elementary, "k");
    bool threw = false;
    try { b.build(); } catch (const std::runtime_error& e) {
        std::string msg = e.what();
        threw = msg.find("duplicate parameter") != std::string::npos;
    }
    CHECK(threw, "Duplicate parameter name should throw with 'duplicate parameter'");
    return 0;
}

int test_validate_bad_reactant_index() {
    bngsim::ModelBuilder b;
    b.add_parameter("k", 0.1);
    b.add_species("A", 10.0);
    // reactant index 5 is out of range (only 1 species, 0-based → 1-based = 6)
    b.add_reaction({5}, {0}, bngsim::RateLawType::Elementary, "k");
    bool threw = false;
    try { b.build(); } catch (const std::runtime_error& e) {
        std::string msg = e.what();
        threw = msg.find("reactant species index") != std::string::npos;
    }
    CHECK(threw, "Out-of-range reactant index should throw");
    return 0;
}

int test_validate_bad_product_index() {
    bngsim::ModelBuilder b;
    b.add_parameter("k", 0.1);
    b.add_species("A", 10.0);
    // product index 3 is out of range (only 1 species)
    b.add_reaction({0}, {3}, bngsim::RateLawType::Elementary, "k");
    bool threw = false;
    try { b.build(); } catch (const std::runtime_error& e) {
        std::string msg = e.what();
        threw = msg.find("product species index") != std::string::npos;
    }
    CHECK(threw, "Out-of-range product index should throw");
    return 0;
}

int test_validate_bad_observable_index() {
    bngsim::ModelBuilder b;
    b.add_parameter("k", 0.1);
    b.add_species("A", 10.0);
    b.add_species("B", 0.0);
    // Observable references species index 5 (0-based → 1-based = 6), out of range
    b.add_observable("bad_obs", {{5, 1.0}});
    b.add_reaction({0}, {1}, bngsim::RateLawType::Elementary, "k");
    bool threw = false;
    try { b.build(); } catch (const std::runtime_error& e) {
        std::string msg = e.what();
        threw = msg.find("observable") != std::string::npos &&
                msg.find("out of range") != std::string::npos;
    }
    CHECK(threw, "Out-of-range observable species index should throw");
    return 0;
}

int test_validate_unknown_elementary_param() {
    bngsim::ModelBuilder b;
    b.add_parameter("k", 0.1);
    b.add_species("A", 10.0);
    b.add_species("B", 0.0);
    // References nonexistent parameter "k_missing"
    b.add_reaction({0}, {1}, bngsim::RateLawType::Elementary, "k_missing");
    bool threw = false;
    try { b.build(); } catch (const std::runtime_error& e) {
        std::string msg = e.what();
        threw = msg.find("Elementary") != std::string::npos &&
                msg.find("unknown parameter") != std::string::npos;
    }
    CHECK(threw, "Unknown Elementary rate param should throw");
    return 0;
}

int test_validate_unknown_functional_func() {
    bngsim::ModelBuilder b;
    b.add_parameter("k", 0.1);
    b.add_species("A", 10.0);
    b.add_species("B", 0.0);
    // References nonexistent function "ghost_func"
    b.add_reaction({0}, {1}, bngsim::RateLawType::Functional, "ghost_func");
    bool threw = false;
    try { b.build(); } catch (const std::runtime_error& e) {
        std::string msg = e.what();
        threw = msg.find("Functional") != std::string::npos &&
                msg.find("unknown function") != std::string::npos;
    }
    CHECK(threw, "Unknown Functional rate function should throw");
    return 0;
}

int test_validate_valid_model_ok() {
    // A well-formed model should build successfully
    bngsim::ModelBuilder b;
    b.add_parameter("k", 0.1);
    int a = b.add_species("A", 100.0);
    int bb = b.add_species("B", 0.0);
    b.add_observable("A_tot", {{a, 1.0}});
    b.add_reaction({a}, {bb}, bngsim::RateLawType::Elementary, "k");
    auto model = b.build();
    CHECK(model.n_species() == 2, "Valid model has 2 species");
    CHECK(model.n_reactions() == 1, "Valid model has 1 reaction");
    CHECK(model.n_observables() == 1, "Valid model has 1 observable");

    // Simulate to confirm it works end-to-end
    bngsim::CvodeSimulator sim(model);
    bngsim::TimeSpec times{0.0, 10.0, 11};
    auto result = sim.run(times);
    CHECK(result.n_times() == 11, "Valid model simulates OK");
    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Issue #42: mratio() must use the modified-Lentz CF so that large-|z|
// Kummer ratios stop overflowing to nan. The previous direct power-series
// summation produced inf/inf=nan for the BNG2.pl-supported parameter range
// hit by test_Mratio_1.bngl (a=-1000, b=9001, z=-10000).
// ═══════════════════════════════════════════════════════════════════════════════

int test_mratio_lentz_overflow_regime() {
    // Helper: evaluate mratio(a,b,z) through ExprTk to exercise the same
    // code path that .net rate laws / parameter expressions use.
    auto eval_mratio = [](double a, double b, double z) {
        bngsim::ExprTkEvaluator ev;
        ev.define_constant("a", a);
        ev.define_constant("b", b);
        ev.define_constant("z", z);
        int id = ev.compile("mratio(a, b, z)");
        return ev.evaluate(id);
    };

    // 1. Issue #42 reference: BNG2.pl's modified-Lentz CF gives
    //    mratio(-1000, 9001, -10000) = 0.46128328365229 (matches
    //    test_Mratio_1_ode.gdat to every printed digit). The naive
    //    series overflowed to nan.
    {
        const double r = eval_mratio(-1000.0, 9001.0, -10000.0);
        CHECK(std::isfinite(r), "issue #42: mratio(-1000,9001,-10000) finite");
        CHECK_CLOSE(r, 0.46128328365229, 1e-12,
                    "issue #42: mratio(-1000,9001,-10000)");
    }

    // 2. Small-|z| regression: the previous naive series handled this fine;
    //    Lentz must also. With a a negative integer the series for M
    //    terminates, so the ratio is exact rational.
    //    M(-2,5,-0.5) = 1 + 1/5 + 1/120  = 145/120 = 1.20833333...
    //    M(-1,6,-0.5) = 1 + 1/12         = 13/12  = 1.08333333...
    //    ratio       = (13/12)/(145/120) = 26/29   = 0.89655172413...
    {
        const double r = eval_mratio(-2.0, 5.0, -0.5);
        CHECK_CLOSE(r, 26.0 / 29.0, 1e-14, "mratio(-2,5,-0.5) = 26/29");
    }

    // 3. z = 0: M(*,*,0) = 1 identically, so the ratio is exactly 1.
    {
        const double r = eval_mratio(-7.0, 3.0, 0.0);
        CHECK_CLOSE(r, 1.0, 1e-14, "mratio(a,b,0) = 1");
    }

    // 4. test_Mratio_1 downstream parameters (BNGL: U1_U0, C_mean, C_sdev).
    //    Reproduces test_Mratio_1_ode.gdat from BNG2.pl bit-for-bit per #42.
    {
        const double a = -1000.0, b = 9001.0, z = -10000.0;
        const double mr0 = eval_mratio(a, b, z);
        const double mr1 = eval_mratio(a + 1.0, b + 1.0, z);

        const double U1_U0 = (-1.0 / b) * mr0;
        const double U2_U1 = (-1.0 / (b + 1.0)) * mr1;
        const double C_mean = -a * (1.0 - z * U1_U0);
        const double C_sdev = std::sqrt(a * (a + 1.0) * z * z * U2_U1 * U1_U0
                                        - a * z * U1_U0 * (1.0 + a * z * U1_U0));

        CHECK_CLOSE(U1_U0, -5.124800396093e-05, 1e-15, "test_Mratio_1 U1_U0");
        CHECK_CLOSE(C_mean, 487.51996039074, 1e-9, "test_Mratio_1 C_mean");
        CHECK_CLOSE(C_sdev, 15.60309027589, 1e-9, "test_Mratio_1 C_sdev");
    }

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// #64 parity: a declared model symbol that collides with an ExprTk reserved
// name (e.g. `frac`) and is *also* used in call form is ambiguous in a single
// flat namespace. The NFsim mu::Parser shim raises a clear error for this; the
// ODE/RuleMonkey ExprTkEvaluator must do the same (same message), instead of
// rewriting to r_<name> and letting ExprTk emit a cryptic "not a function".
// ═══════════════════════════════════════════════════════════════════════════════

int test_reserved_call_form_ambiguity() {
    // (1) Operator form: a declared parameter `frac` shadows the built-in.
    {
        bngsim::ExprTkEvaluator ev;
        double x = 10.0;
        ev.define_constant("frac", 0.3);
        ev.define_variable("x", &x);
        int id = ev.compile("frac * x");
        CHECK_CLOSE(ev.evaluate(id), 3.0, 1e-12, "declared `frac` operator form");
    }

    // (2) Genuine built-in still resolves when no symbol shadows it:
    //     ExprTk frac(2.5) = fractional part = 0.5.
    {
        bngsim::ExprTkEvaluator ev;
        double x = 2.5;
        ev.define_variable("x", &x);
        int id = ev.compile("frac(x)");
        CHECK_CLOSE(ev.evaluate(id), 0.5, 1e-12, "built-in frac(2.5) unshadowed");
    }

    // (3) Ambiguous declare-and-call → clear, deterministic error (parity with
    //     the NFsim mu::Parser shim, same message).
    {
        bngsim::ExprTkEvaluator ev;
        ev.define_constant("frac", 0.3);
        bool threw = false;
        std::string msg;
        try {
            ev.compile("frac(2)");
        } catch (const std::exception &e) {
            threw = true;
            msg = e.what();
        }
        CHECK(threw, "declared `frac` used as `frac(...)` raises");
        CHECK(msg.find("declared model symbol") != std::string::npos &&
                  msg.find("frac") != std::string::npos,
              "ambiguous-call message is the clear #64 form");
    }

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// #90: a user parameter named literally `u_h` aliased the registration key that
// bngsim's built-in Planck constant `_h` occupies after the unconditional
// "_X" → "u_X" remap, so define_variable("u_h") failed with a duplicate-name
// error. The fix reserves the `u_X` constant keys so such a parameter takes the
// transparent `r_<name>` mangling path. The user variable and the built-in must
// then coexist: `u_h` resolves to the user value, `_h` to Planck's constant.
// ═══════════════════════════════════════════════════════════════════════════════

int test_u_constant_key_collision() {
    bngsim::ExprTkEvaluator ev;
    double u_h = 0.5;
    ev.define_variable("u_h", &u_h); // must not throw (pre-fix: duplicate name)

    // (1) `u_h` resolves to the user variable, not Planck's constant.
    {
        int id = ev.compile("u_h * 2");
        CHECK_CLOSE(ev.evaluate(id), 1.0, 1e-12, "user `u_h` resolves to its own value");
    }

    // (2) The built-in `_h` (Planck) still resolves via its `u_h` key — the
    //     two share the source `u_h` namespace but the user var is mangled away.
    {
        int id = ev.compile("_h");
        CHECK_CLOSE(ev.evaluate(id), 6.62607015e-34, 1e-44, "built-in `_h` unshadowed by user `u_h`");
    }

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Issue #1921: a program without Python has no expression tree, so compile()
// reads the text with the engine's own rules, which drop a scalar's empty
// brackets. A name or number written against them, `x()k`, would then be read
// as the one name `xk`: another parameter's value here. It is refused, as the
// tree refuses it under Python.
// ═══════════════════════════════════════════════════════════════════════════════

int test_word_against_empty_call_refused() {
    CHECK(!bngsim::has_expression_printer(), "no printer is installed without Python");
    bngsim::ExprTkEvaluator ev;
    double x = 3.0;
    double k = 2.0;
    double xk = 7.0;
    double x2 = 11.0;
    ev.define_variable("x", &x);
    ev.define_variable("k", &k);
    ev.define_variable("xk", &xk);
    ev.define_variable("x2", &x2);
    for (const char *text : {"x()k", "x()2", "x()_k", "x().5", "k*x()xk"}) {
        bool threw = false;
        std::string msg;
        try {
            ev.compile(text);
        } catch (const std::exception &e) {
            threw = true;
            msg = e.what();
        }
        CHECK(threw, std::string("a word against x() is refused: ") + text);
        CHECK(msg.find("written against 'x()'") != std::string::npos &&
                  msg.find(text) != std::string::npos,
              std::string("the refusal names the text: ") + msg);
    }
    for (const char *text : {"x() k", "x()*k", "k*x()", "(x())k"}) {
        const int id = ev.compile(text);
        CHECK_CLOSE(ev.evaluate(id), 6.0, 1e-15, std::string("a product: ") + text);
    }
    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Issue #2351: the SBML distrib draws, on the engine's own reading of the text
// (no Python printer). A draw compiles only through compile_event_assignment()
// and is refused by name by compile(); it draws from the stream the evaluator
// is given, and with none it throws. No draw's value is written here.
// ═══════════════════════════════════════════════════════════════════════════════

int test_distrib_draws_in_event_assignments() {
    const std::vector<std::string> calls = {
        "distrib_normal(10, 2)",     "distrib_uniform(1, 5)",     "distrib_poisson(40)",
        "distrib_binomial(50, 0.3)", "distrib_bernoulli(0.5)",    "distrib_exponential(0.1)",
        "distrib_gamma(3, 2)",       "distrib_lognormal(1, 0.5)", "distrib_cauchy(5, 2)",
        "distrib_chisquare(4)",      "distrib_laplace(3, 2)",     "distrib_rayleigh(2)"};

    // Reserved in both lists, once each.
    const auto names = bngsim::reserved_names();
    int n_c = 0;
    const char **c_names = bng_reserved_functions(&n_c);
    for (const std::string &call : calls) {
        const std::string name = call.substr(0, call.find('('));
        CHECK(std::count(names.functions.begin(), names.functions.end(), name) == 1,
              "reserved_names() lists " + name + " once");
        int in_c = 0;
        for (int i = 0; i < n_c; ++i)
            in_c += name == c_names[i];
        CHECK(in_c == 1, "bng_reserved_functions() lists " + name + " once");
    }

    bngsim::ExprTkEvaluator ev;
    double k = 2.0;
    ev.define_variable("k", &k);
    std::vector<int> ids;
    for (const std::string &call : calls) {
        const std::string name = call.substr(0, call.find('('));
        for (const std::string &text : {call, "k*" + call, "if(" + call + " > 0, 1, 2)"}) {
            std::string msg;
            try {
                ev.compile(text);
            } catch (const std::exception &e) {
                msg = e.what();
            }
            CHECK(msg.find("'" + name + "' draws a random number") != std::string::npos,
                  "compile() refuses " + text + " by name: " + msg);
        }
        ids.push_back(ev.compile_event_assignment(call));
        CHECK(ev.draws(ids.back()), "draws() reports " + call);
    }
    CHECK(!ev.draws(ev.compile_event_assignment("k + 1")), "an assignment without a draw");

    // With no stream bound, a draw throws, naming the call.
    {
        std::string msg;
        try {
            ev.evaluate(ids[0]);
        } catch (const std::exception &e) {
            msg = e.what();
        }
        CHECK(msg.find("distrib_normal(") != std::string::npos &&
                  msg.find("none is running") != std::string::npos,
              "a draw with no stream is refused by name: " + msg);
    }

    // Equal seeds give equal draws; another seed others; a second evaluation
    // of the same call is another draw (normal is continuous).
    auto draw_all = [&](std::uint64_t seed) {
        std::mt19937_64 rng(seed);
        ev.set_event_rng(&rng);
        std::vector<double> out;
        for (int round = 0; round < 2; ++round)
            for (int id : ids)
                out.push_back(ev.evaluate(id));
        ev.set_event_rng(nullptr);
        return out;
    };
    const std::vector<double> a = draw_all(2351), b = draw_all(2351), c = draw_all(2352);
    CHECK(a == b, "equal seeds give equal draws");
    CHECK(a != c, "another seed gives other draws");
    CHECK(a[0] != a[calls.size()], "a call evaluated again draws again");
    for (double v : a)
        CHECK(std::isfinite(v), "every draw is finite");

    // Arguments outside a distribution's domain stop the evaluation, by name.
    {
        const int bad = ev.compile_event_assignment("distrib_normal(0, -1)");
        std::mt19937_64 rng(1);
        ev.set_event_rng(&rng);
        std::string msg;
        try {
            ev.evaluate(bad);
        } catch (const std::exception &e) {
            msg = e.what();
        }
        ev.set_event_rng(nullptr);
        CHECK(msg.find("distrib_normal(") != std::string::npos &&
                  msg.find("standard deviation must not be negative") != std::string::npos,
              "a negative stdev is refused by name: " + msg);
    }

    // A bracket right after a draw is refused as after any call (issue #1415),
    // in an evaluator that has compiled no draw yet.
    {
        bngsim::ExprTkEvaluator fresh;
        bool threw = false;
        try {
            fresh.compile_event_assignment("distrib_normal(0, 1)(2)");
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "a bracket after a draw is refused");
    }

    // A model scalar may still be named like a draw.
    {
        bngsim::ExprTkEvaluator own;
        double v = 7.0;
        own.define_variable("distrib_normal", &v);
        CHECK_CLOSE(own.evaluate(own.compile("2*distrib_normal")), 14.0, 0.0,
                    "a scalar named distrib_normal, in a rate");
        CHECK_CLOSE(own.evaluate(own.compile_event_assignment("2*distrib_normal")), 14.0, 0.0,
                    "a scalar named distrib_normal, in an event assignment");
    }

    // Through a model: an event assigns one draw to each of two species under
    // SSA, PSA and ODE; the run's seed decides them.
    auto build = [] {
        bngsim::ModelBuilder b;
        const int x = b.add_species("X", 0.0);
        const int y = b.add_species("Y", 0.0);
        b.add_event("draw", "time() >= 1",
                    {{x, "distrib_normal(0, 1)"}, {y, "distrib_normal(0, 1)"}});
        return b.build();
    };
    const bngsim::TimeSpec times{0.0, 2.0, 3};
    auto last = [](const bngsim::Result &r) {
        const auto &d = r.species_data();
        return std::vector<double>(d.end() - 2, d.end());
    };
    for (const char *method : {"ssa", "psa", "ode"}) {
        auto run = [&](std::uint64_t seed) {
            auto model = build();
            if (std::string(method) == "ode") {
                bngsim::SolverOptions opts;
                opts.event_seed = seed;
                return last(bngsim::CvodeSimulator(model).run(times, opts));
            }
            bngsim::SsaSimulator sim(model);
            return last(std::string(method) == "psa" ? sim.run_psa(times, seed, 4.0)
                                                     : sim.run(times, seed));
        };
        const std::vector<double> first = run(5), again = run(5), other = run(6);
        CHECK(first == again, std::string(method) + ": equal seeds give equal draws");
        CHECK(first[0] != first[1], std::string(method) + ": two assignments are two draws");
        CHECK(first[0] != other[0] || first[1] != other[1],
              std::string(method) + ": another seed gives other draws");
    }
    {
        bngsim::ModelBuilder b;
        const int x = b.add_species("X", 0.0);
        b.add_event("bad", "distrib_normal(0, 1) > 0", {{x, "1"}});
        std::string msg;
        try {
            b.build();
        } catch (const std::exception &e) {
            msg = e.what();
        }
        CHECK(msg.find("'distrib_normal' draws a random number") != std::string::npos,
              "a draw in a trigger is refused by name: " + msg);
    }
    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Issue #1489: ExprTk 1e4a80b frees a break or continue used as an operand in a
// loop body twice, so compiling `while (0 > 1) { -break }` aborted the process,
// a heap-use-after-free under AddressSanitizer. The evaluator's parsers turn off
// the control structures BNG has no use for (for, while and repeat loops,
// switch, return), so each is refused with an error that names it. A break or
// continue outside a loop was refused before, so none is left to free. if()
// still compiles: it is BNGL's if().
// ═══════════════════════════════════════════════════════════════════════════════

int test_control_structures_refused() {
    const char *const refused[][2] = {
        {"while", "while (0 > 1) { -break }"},
        {"while", "while (0 > 1) { -continue }"},
        {"for", "for (var i := 0; i < 1; i += 1) { -(break) }"},
        {"repeat", "repeat -break until (1 > 0)"},
        {"switch", "switch { case 1 > 0 : 2; default : 3; }"},
        {"return", "return [1]"},
    };
    for (const auto &entry : refused) {
        const std::string keyword = entry[0];
        const std::string text = entry[1];
        bngsim::ExprTkEvaluator ev;
        bool threw = false;
        std::string msg;
        try {
            ev.compile(text);
        } catch (const std::exception &e) {
            threw = true;
            msg = e.what();
        }
        CHECK(threw, "refused: " + text);
        CHECK(msg.find("'" + keyword + "'") != std::string::npos,
              "the refusal names '" + keyword + "': " + msg);
    }
    bngsim::ExprTkEvaluator ev;
    const int id = ev.compile("if(1 > 0, 2, 3)");
    CHECK_CLOSE(ev.evaluate(id), 2.0, 0.0, "if() still compiles and reads 2");
    return 0;
}

// The parser recurses once for each level of nesting, so a text nested to its
// depth limit needs more stack than a thread may have. Measured on macOS arm64
// with clang, 2046 nested if() take between 2 and 4 MB in a release build (a
// 2 MB thread overflowed at 1,200 levels), and between 24 and 32 MB under
// AddressSanitizer, whose frames are larger: the nightly sanitizer job ran out
// of the main thread's 8 MB there (#2453). So that test runs on a thread whose
// stack is set here. The size is address space reserved; pages are used only as
// deep as the recursion reaches.
constexpr std::size_t kDeepStackBytes = std::size_t{256} << 20;

#ifdef _WIN32
// CI builds the C++ suite on Linux and macOS only, but BNGSIM_BUILD_TESTS is ON
// by default, so a Windows build compiles it. There the body runs on the main
// thread, whose stack tests/CMakeLists.txt reserves at the same 256 MB.
template <class Body> int on_a_stack_of(std::size_t, Body body) { return body(); }
#else
// Run `body` on a thread with a stack of `bytes`, and return what it returned;
// what it throws is thrown here.
template <class Body> int on_a_stack_of(std::size_t bytes, Body body) {
    struct Call {
        Body *body;
        int rc;
        std::exception_ptr thrown;
    } call{&body, 1, nullptr};
    pthread_attr_t attr;
    int failed = pthread_attr_init(&attr);
    if (failed == 0) {
        failed = pthread_attr_setstacksize(&attr, bytes);
        pthread_t thread;
        if (failed == 0) {
            failed = pthread_create(
                &thread, &attr,
                [](void *p) -> void * {
                    auto *c = static_cast<Call *>(p);
                    try {
                        c->rc = (*c->body)();
                    } catch (...) {
                        c->thrown = std::current_exception();
                    }
                    return nullptr;
                },
                &call);
        }
        pthread_attr_destroy(&attr);
        if (failed == 0) {
            failed = pthread_join(thread, nullptr);
        }
    }
    if (failed != 0) {
        throw std::runtime_error("no thread with a " + std::to_string(bytes >> 20) +
                                 " MB stack: " + std::strerror(failed));
    }
    if (call.thrown) {
        std::rethrow_exception(call.thrown);
    }
    return call.rc;
}
#endif

// One expression nested to the parser's depth limit is one statement: the
// bracket it is read in takes it a level past the limit, which is not a
// second statement. One level deeper ExprTk refuses it, as it did.
static int nested_to_the_parsers_limit(bngsim::ExprTkEvaluator &ev) {
    const auto nested = [](int depth) {
        std::string text;
        for (int i = 0; i < depth; ++i) {
            text += "if(k>0,";
        }
        text += "1";
        for (int i = 0; i < depth; ++i) {
            text += ",0)";
        }
        return text;
    };
    const int deepest = ev.compile(nested(2046));
    CHECK_CLOSE(ev.evaluate(deepest), 1.0, 0.0, "2046 nested if() read 1");
    std::string said;
    try {
        ev.compile(nested(2047));
    } catch (const std::exception &e) {
        said = e.what();
    }
    CHECK(said.find("stack depth") != std::string::npos,
          "one level deeper is ExprTk's own refusal: " + said);

    // A second statement after one nested to the limit is still one: the
    // depth runs out in brackets before ExprTk reaches it.
    for (const std::string &second : {std::string(" true"), std::string(" if(k>0,8,9)"),
                                      " " + nested(2046), "\n" + nested(3)}) {
        said.clear();
        try {
            ev.compile(nested(2046) + second);
        } catch (const std::exception &e) {
            said = e.what();
        }
        CHECK(said.find("is more than one statement to ExprTk") != std::string::npos,
              "a second statement after 2046 nested if() is refused: " + said.substr(0, 60) +
                  " ... " + (said.size() > 200 ? said.substr(said.size() - 200) : said));
    }
    return 0;
}

// Issue #2338: the statements of ExprTk's own language that no parser setting
// turns off are refused by name, and so is more than one statement. Without
// Python there is no printer to refuse them first, and ExprTk compiled every
// one: `k := 5` wrote 5 into the model's k each time it was evaluated, and
// `~{var v[4] := {1, 2, 3, 4}; v[n]}` read outside the vector.
int statement_forms_refused() {
    const char *const refused[][2] = {
        {"ExprTk's multi-statement block '~'", "~{1; 2}"},
        {"ExprTk's multi-statement block '~'", "~(1, 2)"},
        {"ExprTk's multi-statement block '~'", "~{var x := 2; x}"},
        {"ExprTk's multi-statement block '~'", "~{var v[4] := {1, 2, 3, 4}; v[k + 2]}"},
        {"ExprTk's multi-switch '[*]'", "[*] { case 1 > 0 : 2; }"},
        {"ExprTk's multi-switch '[*]'", "[ * ] { case 1 > 0 : 2; }"},
        {"ExprTk's if statement", "if (1 > 0) 2; else 3;"},
        {"ExprTk's if statement", "if (1 > 0) 2"},
        {"ExprTk's if statement", "if ((1 > 0)) 2"},
        {"ExprTk's if statement", "if (min(1, 2) > 0) 2"},
        {"ExprTk's if statement", "2 + if (k > 0) 2"},
        {"ExprTk's null statement", "null"},
        {"ExprTk's null statement", "1 + null"},
        {"ExprTk's variable declaration", "var x := 2; x"},
        {"ExprTk's assert statement", "assert(1 > 0)"},
        {"ExprTk's const declaration", "const var x := 2; x"},
        {"ExprTk's special function '$f00'", "$f00(1, 2, 3)"},
        {"ExprTk's special function '$f00'", "1 + $f00(k, j, 2)"},
        {"ExprTk's shift operator 'shl'", "shl(1, 2)"},
        {"ExprTk's shift operator 'shr'", "shr(k, j)"},
        {"ExprTk's assignment ':='", "k := 5"},
        {"ExprTk's assignment ':='", "k : = 5"},
        {"ExprTk's assignment '+='", "k += 1"},
        {"ExprTk's assignment '-='", "k -= 1"},
        {"ExprTk's assignment '*='", "k *= 2"},
        {"ExprTk's assignment '/='", "k /= 2"},
        {"ExprTk's assignment '%='", "k %= 2"},
        {"ExprTk's swap '<=>', an assignment", "k <=> j"},
        {"ExprTk's swap, an assignment", "swap(k, j)"},
        {"a statement separator ';'", "1; 2"},
        {"a statement separator ';'", "1;"},
        {"a statement separator ';'", "true ? 2 : 3;"},
        {"is more than one statement to ExprTk", "(1)(2) true"},
        {"is more than one statement to ExprTk", "1 if(1 > 0, 2, 3)"},
    };
    double k = 3.0;
    double j = 4.0;
    bngsim::ExprTkEvaluator ev;
    ev.define_variable("k", &k);
    ev.define_variable("j", &j);
    const int before = ev.compile("k + j");
    for (const auto &entry : refused) {
        const std::string reason = entry[0];
        const std::string text = entry[1];
        bool threw = false;
        std::string msg;
        try {
            ev.compile(text);
        } catch (const std::exception &e) {
            threw = true;
            msg = e.what();
        }
        CHECK(threw, "refused: " + text);
        CHECK(msg.find(reason) != std::string::npos,
              "the refusal of " + text + " names " + reason + ": " + msg);
        CHECK(msg.find("'" + text + "'") != std::string::npos,
              "the refusal quotes the text as written: " + msg);
    }
    CHECK_CLOSE(k, 3.0, 0.0, "no refused text wrote k");
    CHECK_CLOSE(j, 4.0, 0.0, "no refused text wrote j");

    // A refused text leaves nothing behind: the next one takes the next id,
    // and the text kept for it is its own.
    const int after = ev.compile("k * j");
    CHECK(after == before + 1, "a refused text takes no id");
    CHECK(ev.preprocessed_expr(after) == "k * j", "the text kept under the id is its own");
    CHECK_CLOSE(ev.evaluate(after), 12.0, 0.0, "k * j");
    CHECK_CLOSE(ev.evaluate(before), 7.0, 0.0, "k + j");

    // A refused event assignment that calls a draw leaves no mark on the id
    // the next text takes.
    {
        bngsim::ExprTkEvaluator drawing;
        const int drawn = drawing.compile_event_assignment("distrib_uniform(0, 1)");
        CHECK(drawing.draws(drawn), "a draw compiles in an event assignment");
        std::string said;
        try {
            drawing.compile_event_assignment("distrib_uniform(0, 1);");
        } catch (const std::exception &e) {
            said = e.what();
        }
        CHECK(said.find("a statement separator ';'") != std::string::npos,
              "a draw with a separator after it is refused for the separator: " + said);
        CHECK(!drawing.draws(drawing.compile("1 + 1")), "the next text is no draw");
    }

    // A text that closes a bracket it did not open is not read in brackets,
    // where `1) + (2` would be the sum (1) + (2): ExprTk refuses it as written.
    // A bracket in a comment is none, so the count is ExprTk's lexer's.
    for (const char *text : {"1) + (2", "1 /* ( */ ) + (2", "1 # (\n ) + (2", "1 // (\n ) + (2"}) {
        std::string said;
        try {
            ev.compile(text);
        } catch (const std::exception &e) {
            said = e.what();
        }
        CHECK(said.find("ExprTk compilation failed") != std::string::npos,
              std::string("ExprTk refuses a bracket closed and never opened, ") + text + ": " +
                  said);
    }

    // One expression nested to the parser's depth limit, on a stack it fits.
    if (on_a_stack_of(kDeepStackBytes, [&ev] { return nested_to_the_parsers_limit(ev); }) != 0) {
        return 1;
    }

    // What BNGL does write, and what ExprTk reads as one expression, compiles
    // as it did: brackets of each kind, the ternary, if() with its three
    // arguments, the implicit products, a comment (whose text is not read).
    const std::pair<const char *, double> accepted[] = {
        {"{1}", 1.0},
        {"[1]", 1.0},
        {"1 > 0 ? 2 : 3", 2.0},
        {"if(1 > 0, 2, 3)", 2.0},
        {"if (1 > 0, 2, 3)", 2.0},
        {"if((1 > 0), 2, 3)", 2.0},
        {"if(min(1, 2) > 0, 2, 3)", 2.0},
        {"if (1 > 0, 2, 3) 5", 10.0},
        {"2 (3)", 6.0},
        {"2 k", 6.0},
        {"(k)(j)", 12.0},
        {"1 <= 2", 1.0},
        {"1 < = 2", 1.0},
        {"k == 3", 1.0},
        {"2 /* ; ~ null := */ + 1", 3.0},
        {"2 # var x := 1;", 2.0},
        {"2 // if (1) 2", 2.0},
    };
    for (const auto &entry : accepted) {
        const int id = ev.compile(entry.first);
        CHECK_CLOSE(ev.evaluate(id), entry.second, 0.0,
                    std::string("still reads its value: ") + entry.first);
    }

    // A model's own name that is one of ExprTk's words is registered under
    // another key, and reads as the name it is.
    double var_value = 2.0;
    double null_value = 5.0;
    bngsim::ExprTkEvaluator named;
    named.define_variable("var", &var_value);
    named.define_variable("null", &null_value);
    const int id = named.compile("var + null");
    CHECK_CLOSE(named.evaluate(id), 7.0, 0.0, "a parameter named var and one named null");

    // What ExprTk itself refuses, it still reports: the loop is named, not
    // the declaration inside it.
    std::string msg;
    try {
        ev.compile("for (var i := 0; i < 1; i += 1) { 1 }");
    } catch (const std::exception &e) {
        msg = e.what();
    }
    CHECK(msg.find("'for'") != std::string::npos, "ExprTk's own refusal comes first: " + msg);
    return 0;
}

// A text above that should compile and is refused throws out of the checks: a
// failure of the test, reported as one.
int test_statement_forms_refused() {
    try {
        return statement_forms_refused();
    } catch (const std::exception &e) {
        CHECK(false, std::string("a text that should compile was refused: ") + e.what());
    }
    return 1;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Issue #42 follow-up: surface a one-time warning when any custom function
// registered with the expression evaluator returns nan/inf. The symptom in
// #42 was silent nan propagation; without this diagnostic the next mratio-
// shaped bug would slip past code review again.
// ═══════════════════════════════════════════════════════════════════════════════

int test_nonfinite_return_warning() {
    // Redirect std::cerr to a stringstream so the warning is observable
    // from the test driver.
    std::stringstream captured;
    std::streambuf *old_cerr = std::cerr.rdbuf(captured.rdbuf());
    struct CerrRestorer {
        std::streambuf *buf;
        ~CerrRestorer() {
            if (buf) std::cerr.rdbuf(buf);
        }
    } restorer{old_cerr};

    // User-registered 1-arg function returning nan for x<0, +inf for x>=2,
    // finite otherwise. Drives four call sites:
    //   bad(-1.0)  → nan      (first time: warns)
    //   bad(-1.0)  → nan      (dedup'd: silent — same args)
    //   bad(2.0)   → +inf     (new args: warns)
    //   bad(0.5)   → 0.5      (finite: never warns)
    // Total expected warning lines: 2.
    bngsim::ExprTkEvaluator ev;
    double x = 0.0;
    ev.define_variable("x", &x);
    ev.define_function("bad", bngsim::ExpressionEvaluator::Func1([](double v) -> double {
        if (v < 0.0) return std::nan("");
        if (v >= 2.0) return std::numeric_limits<double>::infinity();
        return v;
    }));
    int id = ev.compile("bad(x)");

    x = -1.0;
    double r1 = ev.evaluate(id);
    CHECK(std::isnan(r1), "bad(-1) returns nan");

    x = -1.0;
    double r2 = ev.evaluate(id);
    CHECK(std::isnan(r2), "bad(-1) again returns nan (dedup test)");

    x = 2.0;
    double r3 = ev.evaluate(id);
    CHECK(std::isinf(r3), "bad(2) returns +inf");

    x = 0.5;
    double r4 = ev.evaluate(id);
    CHECK_CLOSE(r4, 0.5, 1e-15, "bad(0.5) returns 0.5");

    const std::string msg = captured.str();

    // Restore cerr now so subsequent CHECK failures land on the terminal.
    std::cerr.rdbuf(old_cerr);
    restorer.buf = nullptr;

    std::size_t line_count = 0;
    for (char c : msg) {
        if (c == '\n') ++line_count;
    }
    CHECK(line_count == 2,
          "expected 2 warning lines, got " + std::to_string(line_count) + ": " + msg);

    CHECK(msg.find("'bad(-1)'") != std::string::npos,
          "warning should identify the nan call: " + msg);
    CHECK(msg.find("'bad(2)'") != std::string::npos,
          "warning should identify the inf call: " + msg);
    CHECK(msg.find("nan") != std::string::npos, "warning should mention nan");
    CHECK(msg.find("inf") != std::string::npos, "warning should mention inf");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Issue #257: an evaluator and its clone_empty() must share NO ExprTk state.
//
// They used to share the exprtk::parser, on the reasoning that it is a ~100KB
// template object worth not re-constructing per model clone and that #201's
// mutex made the sharing safe. It did not. exprtk's compile() ends with
//
//     symtab_store_.symtab_list_ = expr.get_symbol_table_list();
//
// and never clears it, so a parser keeps a strong handle on the symbol table of
// the last expression compiled through it — and exprtk refcounts symbol tables
// with a plain std::size_t. Two evaluators behind one parser therefore means one
// thread's compile drops the *other* thread's symbol table while that thread is
// churning the same counter with no lock (register_symbol_table, growth of the
// expression vector, its own destructor), and a lost update frees a symbol table
// whose variable addresses are already baked into live compiled nodes.
//
// The two tests below are the two halves of that. This one is the invariant,
// asserted directly and deterministically; the next one is the failure it
// prevents.
// ═══════════════════════════════════════════════════════════════════════════════

int test_evaluator_clone_shares_no_exprtk_state() {
    bngsim::ExprTkEvaluator source;
    double a = 3.0;
    source.define_variable("a", &a);
    const int src_id = source.compile("a * 2");
    CHECK_CLOSE(source.evaluate(src_id), 6.0, 1e-12, "source evaluates its own binding");

    auto clone = source.clone_empty();
    CHECK(clone->n_expressions() == 0, "a clone inherits no compiled expressions");

    // The clone binds the same name to its own storage and recompiles the
    // source's cached preprocessed string — the NetworkModel::clone() contract.
    double b = 10.0;
    clone->define_variable("a", &b);
    const int clone_id = clone->compile_preprocessed(source.preprocessed_expr(src_id));

    // THE invariant. Pre-#257 these two were the same object.
    CHECK(source.parser_identity() != nullptr, "the source built a parser to compile with");
    CHECK(clone->parser_identity() != nullptr, "the clone built a parser to compile with");
    CHECK(clone->parser_identity() != source.parser_identity(),
          "the clone's parser must not be the source's");

    CHECK_CLOSE(clone->evaluate(clone_id), 20.0, 1e-12, "clone reads its own binding");
    CHECK_CLOSE(source.evaluate(src_id), 6.0, 1e-12, "source binding survives the clone");

    // Lazily, too: the parser arrives with the first compile, not with the
    // constructor. That is what keeps the un-sharing free — NetworkModel::clone()
    // default-constructs an evaluator and immediately discards it, and a
    // discarded evaluator that never compiled now costs no parser at all.
    {
        bngsim::ExprTkEvaluator fresh;
        CHECK(fresh.parser_identity() == nullptr, "a fresh evaluator has built no parser");
        fresh.define_constant("k", 2.0);
        fresh.compile("k + 1");
        CHECK(fresh.parser_identity() != nullptr, "the first compile builds the parser");
    }

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Issue #257: cloning and evaluating from many threads at once must be
// memory-safe. This is the shape every run_batch / parameter_scan /
// compute_all_sensitivities fan-out takes — clone the model per worker, rebuild
// its evaluator from the cached preprocessed strings, then integrate against it
// with the GIL released — plus the lazy compile that fires *mid-integration*
// (NetworkModel::event_trigger_residual_expr), which is what puts a compile and
// an evaluate on two threads at the same instant.
//
// CALIBRATION. A concurrency test that cannot fail is worse than no test — it
// reads as coverage — so this one was run against the pre-fix ExprTkEvaluator
// (shared parser, mutex around compile) before being trusted here: this binary
// died in 8 of 8 runs, always inside this case, with the SIGTRAP of the macOS
// malloc freelist check. A standalone harness at the same thread count,
// iteration count and per-iteration work put the rate at 19 of 20 across a wider
// sample and turned up SIGSEGV and SIGBUS too — the same zoo of signatures
// issues #201 and #257 report between them. The fixed design was clean 20 of 20.
//
// Those failure modes are a signal, not an exception, so a regression here takes
// the test binary down rather than printing FAIL; ctest reports it as the binary
// failing, which is the intended report.
// ═══════════════════════════════════════════════════════════════════════════════

int test_concurrent_clone_compile_evaluate() {
    // Sized from the calibration above: fewer threads or iterations and the
    // pre-fix design starts surviving runs. ~0.2 s.
    constexpr int kThreads = 8;
    constexpr int kIters = 400;
    constexpr int kSteps = 2000;
    constexpr int kVars = 8;

    static const char *kExprs[] = {
        "v0 + 2*v1",
        "v2*v3 - v4/2",
        "if(v5 > 1, v6, v7)",
        "sqrt(abs(v0*v1)) + v2",
        "(v3 + v4)*(v5 - v6)",
    };
    constexpr int kNExprs = static_cast<int>(sizeof(kExprs) / sizeof(kExprs[0]));

    // The "built" model every worker clones from.
    bngsim::ExprTkEvaluator source;
    std::vector<double> source_vars(kVars);
    for (int i = 0; i < kVars; ++i) {
        source_vars[i] = 1.0 + i;
        source.define_variable("v" + std::to_string(i), &source_vars[i]);
    }
    std::vector<int> source_ids;
    for (int k = 0; k < kNExprs; ++k) {
        source_ids.push_back(source.compile(kExprs[k]));
    }

    // Every clone binds the same values, so every clone must produce the same
    // numbers. A corrupted-but-not-crashed run shows up here rather than as a
    // signal, and a torn read of a freed symbol table lands nowhere near these.
    std::vector<double> expected;
    for (int k = 0; k < kNExprs; ++k) {
        expected.push_back(source.evaluate(source_ids[k]));
    }

    std::atomic<int> mismatches{0};
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&] {
            try {
                for (int iter = 0; iter < kIters; ++iter) {
                    auto ev = source.clone_empty();
                    // Bound once and never resized: define_variable takes the
                    // address, so the storage has to outlive every evaluate().
                    std::vector<double> vars(kVars);
                    for (int i = 0; i < kVars; ++i) {
                        vars[i] = 1.0 + i;
                        ev->define_variable("v" + std::to_string(i), &vars[i]);
                    }
                    std::vector<int> ids;
                    for (int k = 0; k < kNExprs; ++k) {
                        ids.push_back(
                            ev->compile_preprocessed(source.preprocessed_expr(source_ids[k])));
                    }
                    for (int step = 0; step < kSteps; ++step) {
                        for (int k = 0; k < kNExprs; ++k) {
                            if (std::abs(ev->evaluate(ids[k]) - expected[k]) > 1e-12) {
                                ++mismatches;
                            }
                        }
                        // The lazy memo firing inside the integration: a compile
                        // on this thread while every other thread is evaluating.
                        if (step == kSteps / 2) {
                            ev->compile_preprocessed("v0*v1 + v2");
                        }
                    }
                }
            } catch (const std::exception &) {
                ++failures;
            }
        });
    }
    for (auto &w : workers) {
        w.join();
    }

    CHECK(failures.load() == 0,
          std::to_string(failures.load()) + " worker(s) threw while cloning/compiling");
    CHECK(mismatches.load() == 0,
          std::to_string(mismatches.load()) + " evaluation(s) disagreed with the serial answer");

    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Main
// ═══════════════════════════════════════════════════════════════════════════════

// ═══════════════════════════════════════════════════════════════════════════════
// Issue #523: the public evaluators. fill_dense_fd_jacobian runs the
// steady-state solver's difference-quotient rule (bngsim/fd_jacobian.hpp) on
// compute_derivs, so it must reproduce the closed form on a model that has one;
// compute_propensities is the SSA loop's propensity pass, refresh included.
// ═══════════════════════════════════════════════════════════════════════════════

int test_fd_jacobian_matches_analytical() {
    auto model = bngsim::NetworkModel::from_net(data_path("two_species_reversible.net"));
    const int ns = model.n_species();
    CHECK(ns == 3, "Expected 3 species");
    CHECK(model.analytical_jacobian_complete(), "A + B <-> C has a closed-form Jacobian");

    std::vector<double> y = {100.0, 50.0, 3.0};
    std::vector<double> ja(static_cast<size_t>(ns) * ns, 0.0), jf(ja);
    model.fill_dense_analytical_jacobian(0.0, y.data(), ja.data());
    model.fill_dense_fd_jacobian(0.0, y.data(), jf.data());

    // Column-major: jac[j*ns + i] = ∂f_i/∂x_j. f_A = -kf·A·B + kr·C.
    CHECK_CLOSE(ja[0 * ns + 0], -0.001 * 50.0, 1e-12, "∂f_A/∂A = -kf·B");
    CHECK_CLOSE(ja[1 * ns + 0], -0.001 * 100.0, 1e-12, "∂f_A/∂B = -kf·A");
    CHECK_CLOSE(ja[2 * ns + 0], 0.1, 1e-12, "∂f_A/∂C = kr");
    CHECK_CLOSE(ja[0 * ns + 2], 0.001 * 50.0, 1e-12, "∂f_C/∂A = kf·B");
    for (int k = 0; k < ns * ns; ++k) {
        const double tol = 1e-6 * std::max(1.0, std::abs(ja[k]));
        CHECK(std::abs(jf[k] - ja[k]) <= tol,
              "difference quotient agrees with the closed form at entry " + std::to_string(k) +
                  " (fd=" + std::to_string(jf[k]) + ", analytical=" + std::to_string(ja[k]) + ")");
    }
    return 0;
}

int test_compute_propensities_ssa_convention() {
    // A + A + A -> C at (1/6)·k: propensity (1/6)·k·x(x−1)(x−2), ODE rate k·x³/6.
    auto trimer = bngsim::NetworkModel::from_net(data_path("ssa_aaa.net"));
    CHECK(trimer.n_reactions() == 1, "Expected 1 reaction");
    std::vector<double> y3 = {3.0, 0.0}, y2 = {2.0, 0.0}, a(1), f(2);
    trimer.compute_propensities(0.0, y3.data(), a.data());
    CHECK_CLOSE(a[0], 1.0, 1e-12, "falling factorial at x=3: 3·2·1/6");
    trimer.compute_propensities(0.0, y2.data(), a.data());
    CHECK_CLOSE(a[0], 0.0, 1e-12, "two molecules cannot form a trimer");
    trimer.compute_derivs(0.0, y3.data(), f.data());
    CHECK_CLOSE(f[1], 4.5, 1e-12, "the ODE rate is the monomial 27/6");

    // Functional laws read observables: the pass refreshes them at the state
    // passed in, not the stored one (see the func_composition.net header).
    auto func = bngsim::NetworkModel::from_net(data_path("func_composition.net"));
    CHECK(func.n_reactions() == 3, "Expected 3 reactions");
    std::vector<double> stored = {100.0, 0.0, 50.0}, moved = {300.0, 0.0, 50.0}, af(3);
    func.compute_propensities(0.0, stored.data(), af.data());
    CHECK_CLOSE(af[0], 1000.0, 1e-12, "fRate0·A = k1·A_tot·A at A = 100 (BNGL species factor)");
    CHECK_CLOSE(af[1], -10.0, 1e-12, "_rateLaw1 = -fRate0");
    CHECK_CLOSE(af[2], 2.5, 1e-12, "fRate_cond = k2·C_tot while A_tot <= 200");
    func.compute_propensities(0.0, moved.data(), af.data());
    CHECK_CLOSE(af[0], 9000.0, 1e-12, "fRate0·A refreshed at A = 300");
    CHECK_CLOSE(af[2], 0.0, 1e-12, "fRate_cond's branch switched at A_tot = 300");
    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Issue #1147: a run compiles its state-switch guards into the model's evaluator.
// Compiled per run, a model run N times held N copies of each guard, so a fit's
// model grew without bound. Once per model and text, the second run adds none.
// ═══════════════════════════════════════════════════════════════════════════════

int test_state_switch_guard_compiled_once_per_model() {
    auto model = bngsim::NetworkModel::from_net(data_path("guarded_bend_root.net"));
    bngsim::CvodeSimulator sim(model);
    bngsim::TimeSpec times{0.0, 30.0, 31};
    bngsim::SolverOptions opts;
    opts.sensitivity.state_switch_conditions = {"(Sobs)<(0.001)"};
    opts.sensitivity.state_switch_guards = {"((F>0.5)!=0)"};

    const auto *eval = dynamic_cast<const bngsim::ExprTkEvaluator *>(&model.evaluator());
    CHECK(eval != nullptr, "the model's evaluator is ExprTk's");

    auto first = sim.run(times, opts);
    const int after_first = eval->n_expressions();
    for (int i = 0; i < 5; ++i) {
        model.reset();
        auto again = sim.run(times, opts);
        CHECK_CLOSE(again.species_data().back(), first.species_data().back(), 0.0,
                    "a repeated run is the same run");
    }
    CHECK(eval->n_expressions() == after_first,
          "a repeated run compiles no guard again (" << eval->n_expressions()
                                                     << " expressions, " << after_first
                                                     << " after the first run)");
    CHECK(model.compiled_expression("((F>0.5)!=0)") == model.compiled_expression("((F>0.5)!=0)"),
          "one text, one expression id");
    return 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Issue #2461: a species an assignment rule defines takes no new value by hand.
// ═══════════════════════════════════════════════════════════════════════════════

int test_set_concentration_refuses_a_rule_defined_species() {
    // The fixed species named for a function is the species an assignment rule
    // defines: every run copies the function's value over it. A write of a new
    // value was accepted and then gone. The species that is fixed with no
    // function of its name, and the one that is not fixed, stay writable.
    bngsim::ModelBuilder b;
    b.add_parameter("k", 3.0);
    int a = b.add_species("A", 100.0);
    b.add_species("S", 3.0, true);
    b.add_species("F", 2.0, true);
    b.add_function("S", "k");
    // Not fixed, with a function of its name: no run copies a rule over it.
    b.add_species("G", 1.0);
    b.add_function("G", "2*k");
    b.add_reaction({a}, {}, bngsim::RateLawType::Elementary, "k");
    // Fixed, with a function of its name, and a reactant: the reaction's rate
    // is taken times the slot, so a write does move the run and is taken.
    int r = b.add_species("R", 1.0, true);
    b.add_function("R", "k");
    b.add_reaction({a, r}, {r}, bngsim::RateLawType::Elementary, "k");
    auto model = b.build();
    CHECK(model.species_is_reactant("R") && !model.species_is_reactant("S"),
          "R is a reactant, S is not");
    model.set_concentration("R", 0.0);
    CHECK(model.get_concentration("R") == 0.0,
          "a rule-named species a reaction lists as a reactant is written");
    model.set_concentration("G", 9.0);
    CHECK(model.get_concentration("G") == 9.0,
          "a species that is not fixed is written, whatever function has its name");

    bool refused = false;
    std::string what;
    try {
        model.set_concentration("S", 0.0);
    } catch (const bngsim::RuleDefinedSpeciesWriteError &e) {
        refused = true;
        what = e.what();
    }
    CHECK(refused, "a new value for a rule-defined species must be refused");
    CHECK(what.find("'S'") != std::string::npos && what.find("S := k") != std::string::npos,
          "the refusal names the species and its rule: " + what);
    CHECK(model.get_concentration("S") == 3.0, "a refused write leaves the species as it was");

    model.set_concentration("S", 3.0);       // the value it holds: nothing to discard
    model.set_concentration("S", 4.0, true); // the rule's own value, as a run writes it
    CHECK(model.get_concentration("S") == 4.0, "a run's write of the rule's value is taken");
    model.set_concentration("S", 3.0, true);
    model.set_concentration("F", 7.0); // fixed, no rule
    model.set_concentration("A", 5.0); // not fixed
    CHECK(model.get_concentration("F") == 7.0 && model.get_concentration("A") == 5.0,
          "species no rule defines stay writable");

    bool not_found = false;
    try {
        model.set_concentration("nope", 1.0);
    } catch (const bngsim::RuleDefinedSpeciesWriteError &) {
    } catch (const std::runtime_error &) {
        not_found = true;
    }
    CHECK(not_found, "an unknown species is still a lookup failure, not a refusal");
    return 0;
}

int main() {
    std::cout << "bngsim Phase A tests" << std::endl;
    std::cout << "====================" << std::endl;

    RUN_TEST(test_load_simple_decay);
    RUN_TEST(test_ode_simple_decay);
    RUN_TEST(test_param_update);
    RUN_TEST(test_reset);
    RUN_TEST(test_ode_reversible);
    RUN_TEST(test_ode_steady_state_early_stop);
    RUN_TEST(test_find_steady_state_methods);
    RUN_TEST(test_steady_state_mask_pure_sink);
    RUN_TEST(test_steady_state_solver_jacobian);
    RUN_TEST(test_steady_state_linear_solver_routing);
    RUN_TEST(test_ssa_simple_decay);
    RUN_TEST(test_ssa_reproducibility);
    RUN_TEST(test_ssa_reaction_stats);
    RUN_TEST(test_ssa_fractional_initial_population_rounds);
    RUN_TEST(test_ssa_stuck_records_expressions);
    RUN_TEST(test_observables);
    RUN_TEST(test_c_api);
    RUN_TEST(test_reserved_names);
    RUN_TEST(test_file_export);
    RUN_TEST(test_result_sizes_in_size_t);
    RUN_TEST(test_unwalkable_schedules_are_refused);
    RUN_TEST(test_gdat_function_columns);
    RUN_TEST(test_set_outputs_leaves_the_model_as_evaluated);

    // Regression tests for code review fixes
    RUN_TEST(test_fix1_time_in_functions);
    RUN_TEST(test_fix2_ssa_homodimer);
    RUN_TEST(test_fix3_ssa_fixed_species);
    RUN_TEST(test_issue41_compartmental_fixed_species);
    RUN_TEST(test_fix4_c_api_null_safety);
    RUN_TEST(test_fix5_expr_param_species);

    // Regression: set_param on ConstantExpression
    RUN_TEST(test_fix6_set_param_const_expr);
    RUN_TEST(test_clone_rederives_in_dependency_order);

    // Higher-order SSA propensity tests
    RUN_TEST(test_ssa_aab_propensity);
    RUN_TEST(test_ssa_aaa_propensity);
    RUN_TEST(test_ssa_abc_propensity);

    // Rate law changes: deprecated Sat/Hill auto-rewrite to Functional, MM tQSSA
    RUN_TEST(test_sat_loads_with_rewrite_warning);
    RUN_TEST(test_hill_loads_with_rewrite_warning);
    RUN_TEST(test_mm_tqssa);
    RUN_TEST(test_gross_flux_balanced_pool);
    RUN_TEST(test_mm_tqssa_stiff_root);
    RUN_TEST(test_mm_tqssa_negative_substrate);

    // Table functions (ADR-001 §3.12)
    RUN_TEST(test_tfun_time_indexed);
    RUN_TEST(test_tfun_param_indexed);
    RUN_TEST(test_tfun_from_arrays);
    RUN_TEST(test_tfun_clone);

    // Function composition + && operator + empty groups (Session 12 fixes)
    RUN_TEST(test_func_composition);

    // ExprTk case-sensitivity fix (Session 16, Kholodenko_2000 bug)
    RUN_TEST(test_case_sensitivity);

    // Graph coloring for sparse Jacobian (Session 18)
    RUN_TEST(test_graph_coloring);

    // Analytical Jacobian for mass-action models (Session 19)
    RUN_TEST(test_analytical_jacobian);

    // Jacobian strategy flag (Session 20)
    RUN_TEST(test_jacobian_strategy);

    // Event support (Session 66, P0)
    RUN_TEST(test_event_bolus_dose);

    // Issue #42: mratio() Lentz CF (no nan on large |z|)
    RUN_TEST(test_mratio_lentz_overflow_regime);
    RUN_TEST(test_reserved_call_form_ambiguity);
    RUN_TEST(test_u_constant_key_collision);
    RUN_TEST(test_word_against_empty_call_refused);
    RUN_TEST(test_control_structures_refused);
    RUN_TEST(test_statement_forms_refused);
    RUN_TEST(test_distrib_draws_in_event_assignments);

    // Issue #42 follow-up: nan/inf return diagnostic for custom functions
    RUN_TEST(test_nonfinite_return_warning);

    std::cout << "\n--- ExprTk evaluator thread safety (issue #257) ---" << std::endl;
    RUN_TEST(test_evaluator_clone_shares_no_exprtk_state);
    RUN_TEST(test_concurrent_clone_compile_evaluate);

    // Model validation on construction (Session 65, P9)
    RUN_TEST(test_validate_duplicate_species);
    RUN_TEST(test_validate_duplicate_params);
    RUN_TEST(test_validate_bad_reactant_index);
    RUN_TEST(test_validate_bad_product_index);
    RUN_TEST(test_validate_bad_observable_index);
    RUN_TEST(test_validate_unknown_elementary_param);
    RUN_TEST(test_validate_unknown_functional_func);
    RUN_TEST(test_validate_valid_model_ok);

    // Issue #523: the public evaluators.
    RUN_TEST(test_fd_jacobian_matches_analytical);
    RUN_TEST(test_compute_propensities_ssa_convention);

    // Issue #1147: a run's state-switch guards are compiled once per model.
    RUN_TEST(test_state_switch_guard_compiled_once_per_model);

    // Issue #2461: a rule-defined species is not written by hand.
    RUN_TEST(test_set_concentration_refuses_a_rule_defined_species);

    std::cout << std::endl;
    std::cout << tests_passed << "/" << tests_run << " tests passed." << std::endl;

    return (tests_passed == tests_run) ? 0 : 1;
}
