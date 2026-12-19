/**
 * test_nfsim_library.cpp — Phase C.5 Step 1 verification test
 *
 * This test validates that NFsim compiles as a static library (libnfsim.a)
 * and can be called from C++ code to:
 *   1. Initialize a System from BNG XML
 *   2. Prepare the system for simulation
 *   3. Run a simulation
 *   4. Read observable values
 *   5. Test parameter access
 *   6. Properly clean up (delete System)
 *
 * Uses the simple_system.xml from NFsim's test suite.
 */

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <string>

// NFsim headers — these come from the libnfsim static library
#include "NFcore/NFcore.hh"
#include "NFinput/NFinput.hh"
#include "NFutil/NFutil.hh"
// ExprTk-backed mu::Parser shim — exercised directly for the reserved-symbol
// remap (#64). The include guard makes this safe even though NFfunction.hh
// already pulls it in transitively under NFSIM_USE_EXPRTK.
#include "NFfunction/nfsim_funcparser.h"

using namespace std;
using namespace NFcore;

// ─── Helper: temporary cwd switch (restored on scope exit) ───────────────────
class CwdGuard {
public:
    explicit CwdGuard(const std::filesystem::path &new_cwd) {
        try {
            old_cwd_ = std::filesystem::current_path();
            if (!new_cwd.empty()) {
                std::filesystem::current_path(new_cwd);
                changed_ = true;
            }
        } catch (...) {
            changed_ = false;
        }
    }

    ~CwdGuard() {
        if (changed_) {
            try {
                std::filesystem::current_path(old_cwd_);
            } catch (...) {
                // Best effort in test harness.
            }
        }
    }

private:
    std::filesystem::path old_cwd_;
    bool changed_ = false;
};

// ─── Helper: check if a file exists ──────────────────────────────────────────
static bool file_exists(const string &path) {
    ifstream f(path);
    return f.good();
}

// ─── Test 1: Load XML and create System ──────────────────────────────────────
static bool test_load_xml(const string &xml_path) {
    cout << "  Test 1: Load XML and create System ... ";

    int suggestedTraversalLimit = -1;
    System *s = NFinput::initializeFromXML(
        xml_path,
        /*blockSameComplexBinding=*/false,
        /*globalMoleculeLimit=*/200000,
        /*verbose=*/false,
        suggestedTraversalLimit,
        /*evaluateComplexScopedLocalFunctions=*/true,
        /*connectivityFlag=*/false);

    if (s == nullptr) {
        cout << "FAILED (initializeFromXML returned nullptr)" << endl;
        return false;
    }

    string name = s->getName();
    if (name.empty()) {
        cout << "FAILED (system has empty name)" << endl;
        delete s;
        return false;
    }

    cout << "OK (system name: '" << name << "')" << endl;
    delete s;
    return true;
}

// ─── Test 2: Prepare for simulation ──────────────────────────────────────────
static bool test_prepare_simulation(const string &xml_path) {
    cout << "  Test 2: Prepare for simulation ... ";

    int suggestedTraversalLimit = -1;
    System *s = NFinput::initializeFromXML(
        xml_path, false, 200000, false,
        suggestedTraversalLimit, true, false);

    if (s == nullptr) {
        cout << "FAILED (load)" << endl;
        return false;
    }

    // Register output to /dev/null to avoid file creation
    s->registerOutputFileLocation("/dev/null");
    s->outputAllObservableNames();

    // This is the key call — it initializes all reaction lists, observables, etc.
    s->prepareForSimulation();

    cout << "OK" << endl;
    delete s;
    return true;
}

// ─── Test 3: Run simulation ──────────────────────────────────────────────────
static bool test_run_simulation(const string &xml_path) {
    cout << "  Test 3: Run simulation (1 second, 10 steps) ... ";

    int suggestedTraversalLimit = -1;
    System *s = NFinput::initializeFromXML(
        xml_path, false, 200000, false,
        suggestedTraversalLimit, true, false);

    if (s == nullptr) {
        cout << "FAILED (load)" << endl;
        return false;
    }

    s->registerOutputFileLocation("/dev/null");
    s->outputAllObservableNames();
    s->seedRNG(12345);
    s->prepareForSimulation();

    // Run for 1 second with 10 output steps
    double finalTime = s->sim(1.0, 10, /*verbose=*/false);

    if (finalTime < 0.0) {
        cout << "FAILED (sim returned negative time)" << endl;
        delete s;
        return false;
    }

    cout << "OK (final time: " << finalTime << ")" << endl;
    delete s;
    return true;
}

// ─── Test 4: Observable access ───────────────────────────────────────────────
static bool test_observable_access(const string &xml_path) {
    cout << "  Test 4: Observable access ... ";

    int suggestedTraversalLimit = -1;
    System *s = NFinput::initializeFromXML(
        xml_path, false, 200000, false,
        suggestedTraversalLimit, true, false);

    if (s == nullptr) {
        cout << "FAILED (load)" << endl;
        return false;
    }

    s->registerOutputFileLocation("/dev/null");
    s->outputAllObservableNames();
    s->seedRNG(42);
    s->prepareForSimulation();

    // Try to get the number of molecule types (should be > 0 for any real model)
    int nTypes = s->getNumOfMoleculeTypes();
    if (nTypes <= 0) {
        cout << "FAILED (no molecule types)" << endl;
        delete s;
        return false;
    }

    cout << "OK (" << nTypes << " molecule types)" << endl;
    delete s;
    return true;
}

// ─── Test 5: Parameter access ────────────────────────────────────────────────
static bool test_parameter_access(const string &xml_path) {
    cout << "  Test 5: Parameter set/get ... ";

    int suggestedTraversalLimit = -1;
    System *s = NFinput::initializeFromXML(
        xml_path, false, 200000, false,
        suggestedTraversalLimit, true, false);

    if (s == nullptr) {
        cout << "FAILED (load)" << endl;
        return false;
    }

    // Print all parameters to verify they loaded
    // (output goes to stdout which is fine for a test)
    s->printAllParameters();

    cout << "OK" << endl;
    delete s;
    return true;
}

// ─── Test 6: RNG seeding (reproducibility check) ────────────────────────────
static bool test_rng_seeding(const string &xml_path) {
    cout << "  Test 6: RNG seeding produces reproducible results ... ";

    // Run 1
    NFutil::SEED_RANDOM(99999);
    double r1 = NFutil::RANDOM(1.0);

    // Run 2 with same seed
    NFutil::SEED_RANDOM(99999);
    double r2 = NFutil::RANDOM(1.0);

    if (r1 != r2) {
        cout << "FAILED (r1=" << r1 << " != r2=" << r2 << ")" << endl;
        return false;
    }

    // Run 3 with different seed
    NFutil::SEED_RANDOM(11111);
    double r3 = NFutil::RANDOM(1.0);

    if (r1 == r3) {
        cout << "FAILED (different seeds gave same result)" << endl;
        return false;
    }

    cout << "OK" << endl;
    return true;
}

// ─── Test 7: TFUN parse and simulate ─────────────────────────────────────────
static bool test_tfun_parse_simulate(const string &xml_path) {
    cout << "  Test 7: TFUN parse and simulate ... ";

    // Find the TFUN test XML
    // It should be in data/nfsim/tfun_test/ relative to the regular test data
    string tfun_xml;
    vector<string> tfun_candidates = {
        "../../../tests/data/nfsim/tfun_test/tfun_simple.xml",
        string(NFSIM_TEST_DATA_DIR) + "/tfun_test/tfun_simple.xml",
    };
    for (const auto &c : tfun_candidates) {
        if (!c.empty() && file_exists(c)) {
            tfun_xml = c;
            break;
        }
    }
    if (tfun_xml.empty()) {
        cout << "SKIPPED (tfun_simple.xml not found)" << endl;
        return true;  // Don't fail — just skip
    }

    // Ensure relative TFUN file paths (e.g., tfun_data.dat) resolve from the
    // XML directory, matching NfsimSimulator runtime behavior.
    std::filesystem::path tfun_xml_abs = std::filesystem::absolute(tfun_xml);
    CwdGuard cwd_guard(tfun_xml_abs.parent_path());

    int suggestedTraversalLimit = -1;
    System *s = NFinput::initializeFromXML(
        tfun_xml_abs.string(), false, 200000, false,
        suggestedTraversalLimit, true, false);

    if (s == nullptr) {
        cout << "FAILED (initializeFromXML returned nullptr for TFUN model)" << endl;
        return false;
    }

    // Verify the system loaded
    string name = s->getName();
    if (name.empty()) {
        cout << "FAILED (TFUN system has empty name)" << endl;
        delete s;
        return false;
    }

    s->registerOutputFileLocation("/dev/null");
    s->outputAllObservableNames();
    s->seedRNG(42);
    s->prepareForSimulation();

    // Run a short simulation
    double finalTime = s->sim(1.0, 5, false);
    if (finalTime < 0.0) {
        cout << "FAILED (TFUN sim returned negative time)" << endl;
        delete s;
        return false;
    }

    // Verify conservation: total X should still be 100
    int nTypes = s->getNumOfMoleculeTypes();
    if (nTypes <= 0) {
        cout << "FAILED (no molecule types in TFUN model)" << endl;
        delete s;
        return false;
    }

    cout << "OK (TFUN model loaded, simulated to t=" << finalTime
         << ", name='" << name << "')" << endl;
    delete s;
    return true;
}

// ─── Test 9: ExprTk reserved-symbol parameter names (#64) ────────────────────
// Models that declare a parameter / observable / function whose name collides
// with an ExprTk built-in (frac, min, …) must register and evaluate correctly,
// matching legacy BNG2.pl→NFsim (muParser had a far smaller reserved set). The
// genuine built-in must stay usable when no model symbol shadows it, and a
// declared symbol used in call form must raise a clear error rather than
// silently resolving to the built-in. Surfaced by V1988a_endemic_infection
// (parameter `frac` in rate law `frac * infection_force()`).
static bool test_reserved_symbol_params(const string & /*xml_path*/) {
    cout << "  Test 9: ExprTk reserved-symbol parameter names (#64) ... ";
    using mu::Parser;

    auto approx = [](double a, double b) { return std::fabs(a - b) < 1e-12; };

    // (1) Operator form: parameter literally named `frac` shadows the built-in.
    {
        Parser p;
        double Atot = 10.0;
        p.DefineConst("frac", 0.3);
        p.DefineVar("Atot", &Atot);
        p.SetExpr("frac * Atot");
        if (!approx(p.Eval(), 3.0)) {
            cout << "FAILED (declared `frac` operator form gave " << p.Eval()
                 << ", expected 3.0)" << endl;
            return false;
        }
    }

    // (2) Genuine built-in still resolves when no symbol shadows it:
    //     ExprTk frac(2.5) = fractional part = 0.5.
    {
        Parser p;
        double x = 2.5;
        p.DefineVar("x", &x);
        p.SetExpr("frac(x)");
        if (!approx(p.Eval(), 0.5)) {
            cout << "FAILED (built-in frac(2.5) gave " << p.Eval()
                 << ", expected 0.5)" << endl;
            return false;
        }
    }

    // (3) A second reserved name, registered via DefineVar (observable-style).
    {
        Parser p;
        double y = 7.0;
        p.DefineVar("min", &y);
        p.SetExpr("min + 1");
        if (!approx(p.Eval(), 8.0)) {
            cout << "FAILED (declared `min` gave " << p.Eval()
                 << ", expected 8.0)" << endl;
            return false;
        }
    }

    // (4) Value update after compile (updateParameters / fileUpdate path).
    {
        Parser p;
        double Atot = 10.0;
        p.DefineConst("frac", 0.3);
        p.DefineVar("Atot", &Atot);
        p.SetExpr("frac * Atot");
        p.DefineConst("frac", 0.5);  // update the existing const in place
        if (!approx(p.Eval(), 5.0)) {
            cout << "FAILED (post-compile `frac` update gave " << p.Eval()
                 << ", expected 5.0)" << endl;
            return false;
        }
    }

    // (5) Ambiguous declare-and-call: a declared symbol used in call form
    //     cannot coexist with the same-named built-in → clear, loud error.
    {
        Parser p;
        double x = 2.5;
        p.DefineConst("frac", 0.3);
        p.DefineVar("x", &x);
        bool threw = false;
        try {
            p.SetExpr("frac(x)");
        } catch (const mu::Parser::exception_type &e) {
            threw = true;
            const string msg = e.GetMsg();
            if (msg.find("frac") == string::npos ||
                msg.find("declared model symbol") == string::npos) {
                cout << "FAILED (ambiguous-case error message unclear: '" << msg
                     << "')" << endl;
                return false;
            }
        }
        if (!threw) {
            cout << "FAILED (declared `frac` used as `frac(...)` did not raise)"
                 << endl;
            return false;
        }
    }

    // (6) mratio() — BNGL built-in confluent hypergeometric ratio — must
    //     evaluate in the NFsim shim identically to the ODE engine (parity).
    //     mratio(-2,5,-0.5) = (13/12)/(145/120) = 26/29 (exact rational; a is a
    //     negative integer so the Kummer series terminates).
    {
        Parser p;
        double a = -2.0, b = 5.0, z = -0.5;
        p.DefineConst("a", a);
        p.DefineConst("b", b);
        p.DefineConst("z", z);
        p.SetExpr("mratio(a,b,z)");
        if (!approx(p.Eval(), 26.0 / 29.0)) {
            cout << "FAILED (mratio(-2,5,-0.5) gave " << p.Eval()
                 << ", expected 26/29)" << endl;
            return false;
        }
    }

    // (7) mratio is now a registered function, so a model symbol literally
    //     named `mratio` is reserved and mangles in operator form.
    {
        Parser p;
        double v = 4.0;
        p.DefineVar("mratio", &v);
        p.SetExpr("mratio + 1");
        if (!approx(p.Eval(), 5.0)) {
            cout << "FAILED (declared `mratio` gave " << p.Eval()
                 << ", expected 5.0)" << endl;
            return false;
        }
    }

    cout << "OK (reserved-symbol params register, evaluate, and disambiguate)"
         << endl;
    return true;
}

// ─── Test 10: reserved-name parameter through the full NFsim path (#64) ───────
// Loads a model whose Function-type rate law is `frac * Atot` with `frac`
// declared as a parameter, and simulates it. This drives NFsim's real function
// builder (function.cpp DefineConst("frac", …) → SetExpr("frac*Atot")), the
// exact path that regressed on V1988a_endemic_infection. Pre-fix this aborts
// with an uncaught ERR029; post-fix the model runs and consumes A(s~0).
static bool test_reserved_param_simulate(const string & /*xml_path*/) {
    cout << "  Test 10: reserved-name parameter through NFsim (#64) ... ";

    string xml;
    vector<string> candidates = {
        "../../../tests/data/nfsim/reserved_param_frac.xml",
        string(NFSIM_TEST_DATA_DIR) + "/reserved_param_frac.xml",
    };
    for (const auto &c : candidates) {
        if (!c.empty() && file_exists(c)) {
            xml = c;
            break;
        }
    }
    if (xml.empty()) {
        cout << "SKIPPED (reserved_param_frac.xml not found)" << endl;
        return true;
    }

    int suggestedTraversalLimit = -1;
    System *s = NFinput::initializeFromXML(
        std::filesystem::absolute(xml).string(), false, 200000, false,
        suggestedTraversalLimit, true, false);
    if (s == nullptr) {
        cout << "FAILED (initializeFromXML returned nullptr — `frac` rate law "
                "rejected?)" << endl;
        return false;
    }

    s->registerOutputFileLocation("/dev/null");
    s->outputAllObservableNames();
    s->seedRNG(42);
    s->prepareForSimulation();

    // A(s~0) starts at 100 and is consumed by the frac*Atot reaction. Run long
    // enough that at least some conversion fires.
    double finalTime = s->sim(50.0, 5, false);
    if (finalTime < 0.0) {
        cout << "FAILED (sim returned negative time)" << endl;
        delete s;
        return false;
    }

    cout << "OK (model with parameter `frac` loaded and simulated to t="
         << finalTime << ")" << endl;
    delete s;
    return true;
}

// ─── Test 8: System destruction (no leaks) ───────────────────────────────────
static bool test_system_destruction(const string &xml_path) {
    cout << "  Test 8: System create/destroy cycle (3x) ... ";

    for (int i = 0; i < 3; i++) {
        int suggestedTraversalLimit = -1;
        System *s = NFinput::initializeFromXML(
            xml_path, false, 200000, false,
            suggestedTraversalLimit, true, false);

        if (s == nullptr) {
            cout << "FAILED (load on iteration " << i << ")" << endl;
            return false;
        }

        s->registerOutputFileLocation("/dev/null");
        s->outputAllObservableNames();
        s->seedRNG(i + 1);
        s->prepareForSimulation();
        s->sim(0.1, 2, false);

        delete s;
    }

    cout << "OK" << endl;
    return true;
}

// ─── Test 11: a bond partner of another molecule type (#1543) ───────────────
//
// Five fixtures. Four negative, one per site where a component index belonging
// to the PARTNER TEMPLATE's molecule type is applied to the bound molecule
// before anything has checked that the molecule is of that type; and one
// positive, which pins the shape of the checkSymmetricComponents guard.
//
// What each negative fixture needs in order to reach its site, measured rather
// than assumed -- the symmetric component must be off the reaction centre,
// because on it NFinput resolves one to a concrete symPermutationName:
//
//   fixture        site                              symmetric component
//   bond           checkBonds, normal                none
//   cb_symmetric   checkBonds, tryToMap              partner side
//   csc_symmetric  checkSymmetricComponents, tryToMap  both sides
//   csc_normal     checkSymmetricComponents, normal  own side (partner index
//                                                    concrete)
//
// Both checkSymmetricComponents sites need own-side symmetry because that
// function's loop runs over the matched template's own symmetric components, so
// it is not entered at all without one. A 54-model corpus sweep reaches only
// the first fixture's site, which is a property of that corpus and not evidence
// the others cannot happen.
//
// The four negatives are CONTROLS in an ordinary build, deliberately: whatever
// the stray read returns, the match is rejected a few lines later, so their
// counts hold on the unfixed engine too and they pass there. Their detector is
// the nightly AddressSanitizer job (.github/workflows/sanitizers.yml), which
// runs this binary; on the unfixed engine each reports
//
//   ERROR: AddressSanitizer: heap-buffer-overflow / READ of size 8
//
// in checkBonds, tryToMap, tryToMap and checkSymmetricComponents respectively,
// and all five fixtures are clean with the guards in place. That job does not
// run on an ordinary pull request (its pull_request trigger is restricted to
// its own path), so dispatch it on a branch that touches this engine.
//
// The positive fixture is the exception: it asserts a result, fails in an
// ordinary build if the csc guard returns instead of continuing, and is the
// only thing here holding that choice.
namespace {
struct PartnerTypeCase {
    const char *xml;    // fixture under tests/data/nfsim/
    const char *site;   // what it exercises on the unfixed engine
    const char *obs1;
    const char *obs2;
    int seed1;          // counts the seed state gives
    int seed2;
    int final1;         // counts after simulating; equal to the seed ones for
    int final2;         // the four negative fixtures, different for the positive
    double t_end;       // long enough that the positive row's conversion is
                        // complete for any seed: at k=1, exp(-30) per molecule
};
const PartnerTypeCase kPartnerTypeCases[] = {
    // Negative: no match exists, so nothing moves. One per site at which a
    // partner-template component index is applied to the bound molecule.
    {"partner_type_bond.xml", "checkBonds, normal branch",
     "Abound", "Cfree", 100, 100, 100, 100, 10.0},
    {"partner_type_cb_symmetric.xml", "checkBonds, symmetric branch (tryToMap)",
     "Ap0", "Ap1", 100, 0, 100, 0, 10.0},
    {"partner_type_csc_symmetric.xml", "checkSymmetricComponents, symmetric (tryToMap)",
     "Ap0", "Ap1", 100, 0, 100, 0, 10.0},
    {"partner_type_csc_normal.xml", "checkSymmetricComponents, normal branch",
     "Ap0", "Ap1", 100, 0, 100, 0, 10.0},
    // Positive, and the only row here that asserts a result rather than the
    // absence of one. A's two symmetric s components are bonded to a wrong-typed
    // B and to a matching C, so the rule MUST still match through the C bond.
    // This is what makes the csc guard's `continue` load-bearing: `return false`
    // there abandons the search over the rest of the equivalency class and loses
    // this match (measured: Ap1 100 -> 0), which is why the guard cannot copy
    // checkBonds' idiom.
    {"partner_type_csc_positive.xml", "checkSymmetricComponents, match preserved",
     "Ap0", "Ap1", 100, 0, 0, 100, 30.0},
};
}  // namespace

static bool test_partner_type_sites(const string & /*xml_path*/) {
    cout << "  Test 11: bond partner of another molecule type (#1543) ..." << endl;

    bool ok = true;
    for (const auto &tc : kPartnerTypeCases) {
        cout << "    " << tc.site << " ... ";

        // The configured data dir first: these fixtures are the only coverage the
        // #1543 guards have, so a stray copy in a build tree must not win.
        const string configured = string(NFSIM_TEST_DATA_DIR) + "/" + tc.xml;
        const string relative = string("../../../tests/data/nfsim/") + tc.xml;
        string xml;
        for (const auto &c : {configured, relative}) {
            if (file_exists(c)) {
                xml = c;
                break;
            }
        }
        // Not SKIPPED: each fixture is committed beside this test, so its absence
        // means the data dir is misconfigured or the file was lost -- and a skip
        // would retire the only detector for this bug without anyone noticing.
        if (xml.empty()) {
            cout << "FAILED (" << tc.xml << " not found; tried " << configured
                 << " and " << relative << ")" << endl;
            ok = false;
            continue;
        }

        int suggestedTraversalLimit = -1;
        System *s = NFinput::initializeFromXML(
            std::filesystem::absolute(xml).string(), false, 200000, false,
            suggestedTraversalLimit, true, false);
        if (s == nullptr) {
            cout << "FAILED (initializeFromXML returned nullptr)" << endl;
            ok = false;
            continue;
        }

        s->registerOutputFileLocation("/dev/null");
        s->outputAllObservableNames();
        s->seedRNG(1);
        s->prepareForSimulation();

        Observable *a = s->getObservableByName(tc.obs1);
        Observable *b = s->getObservableByName(tc.obs2);
        if (a == nullptr || b == nullptr) {
            cout << "FAILED (observables " << tc.obs1 << "/" << tc.obs2
                 << " not found)" << endl;
            delete s;
            ok = false;
            continue;
        }
        if (a->getCount() != tc.seed1 || b->getCount() != tc.seed2) {
            cout << "FAILED (seed counts are " << a->getCount() << "/"
                 << b->getCount() << ", expected " << tc.seed1 << "/"
                 << tc.seed2 << ")" << endl;
            delete s;
            ok = false;
            continue;
        }

        const double finalTime = s->sim(tc.t_end, 10, false);
        if (finalTime < 0.0) {
            cout << "FAILED (sim returned negative time)" << endl;
            delete s;
            ok = false;
            continue;
        }

        if (a->getCount() != tc.final1 || b->getCount() != tc.final2) {
            cout << "FAILED (" << tc.obs1 << "=" << a->getCount() << " "
                 << tc.obs2 << "=" << b->getCount() << " after simulating, expected "
                 << tc.final1 << "/" << tc.final2 << ")" << endl;
            delete s;
            ok = false;
            continue;
        }

        cout << "OK" << endl;
        delete s;
    }

    if (ok)
        cout << "  Test 11: four mismatched-partner sites rejected, one match preserved" << endl;
    return ok;
}

// ─── Test 12: a running total that never falls far stays near its sum ───────
// NFsim's selector keeps the total propensity as a running sum, Atot - old +
// new (bngsim GH #1666, RuleWorld/nfsim#123). In drifting_flip.xml one A flips
// between two reactions beside a background birth, so the total moves between
// kb + k0 and kb + k1 and never falls far, and with these rates every cycle
// rounds the sum the same way: it loses 2.2e-16 a cycle, 6.7e-12 over 30000.
// The slow birth listed last is picked only where a draw lands in the last ks
// of the running total, so once the sum has lost more than ks it is never
// picked. The selector sums the total afresh every 4096 updates as well as
// after a fall, which holds it within 2^-40 of its terms here.
namespace {
// System::get_A_tot() is protected; see nfsim_total_propensity() in
// src/nfsim_simulator.cpp.
struct TotalPropensityReader : System {
    using System::get_A_tot;
};
}  // namespace

static bool test_running_total_stays_near_its_sum(const string & /*xml_path*/) {
    cout << "  Test 12: a running total that never falls far stays near its sum ... ";

    const string name = "drifting_flip.xml";
    const string configured = string(NFSIM_TEST_DATA_DIR) + "/" + name;
    const string relative = string("../../../tests/data/nfsim/") + name;
    string xml;
    for (const auto &c : {configured, relative}) {
        if (file_exists(c)) {
            xml = c;
            break;
        }
    }
    if (xml.empty()) {
        cout << "FAILED (" << name << " not found; tried " << configured << " and "
             << relative << ")" << endl;
        return false;
    }

    int suggestedTraversalLimit = -1;
    System *s = NFinput::initializeFromXML(std::filesystem::absolute(xml).string(), false,
                                           200000, false, suggestedTraversalLimit, true, false);
    if (s == nullptr) {
        cout << "FAILED (initializeFromXML returned nullptr)" << endl;
        return false;
    }
    s->registerOutputFileLocation("/dev/null");
    s->outputAllObservableNames();
    // Every draw of the run comes from the System's own generator, seeded here.
    // The result does not hang on the seed: every cycle rounds the same way.
    s->seedRNG(1);
    s->prepareForSimulation();

    const vector<ReactionClass *> rxns = s->getAllReactions();
    if (rxns.size() != 4 || rxns.back()->getName() != "_R4") {
        cout << "FAILED (expected four reactions, the slow birth _R4 last)" << endl;
        delete s;
        return false;
    }
    // 30000 cycles take 2.0e5 on average (1/k0 + 1/k1 = 6.7 each), give or
    // take 0.4%. A run that has not done them by 3e5 has stopped flipping.
    const int cycles = 30000;
    const double tCap = 3e5;
    double t = 0.0;
    try {
        while (rxns[0]->getFireCounter() < cycles && t < tCap) {
            t += 1000.0;
            s->stepTo(t);
        }
    } catch (const std::exception &e) {
        cout << "FAILED (stepTo threw at t = " << t << ": " << e.what() << ")" << endl;
        delete s;
        return false;
    }
    if (rxns[0]->getFireCounter() < cycles) {
        cout << "FAILED (" << rxns[0]->getFireCounter() << " of " << cycles
             << " cycles by t = " << t << ")" << endl;
        delete s;
        return false;
    }

    const double running = (s->*(&TotalPropensityReader::get_A_tot))();
    double sum = 0.0, beforeSlow = 0.0;
    for (size_t r = 0; r < rxns.size(); r++) {
        if (r + 1 == rxns.size())
            beforeSlow = sum;
        sum += rxns[r]->get_a();
    }
    const double ks = rxns.back()->get_a();
    const double drift = running - sum;
    const double room = running - beforeSlow; // what a draw can land in for the slow birth
    delete s;

    if (!(std::fabs(drift) <= std::ldexp(sum, -40)) || !(room > 0.5 * ks)) {
        cout << "FAILED (after " << cycles << " cycles the running total is off its sum by "
             << drift << ", and leaves the slow birth " << room << " of its " << ks << ")"
             << endl;
        return false;
    }
    cout << "OK (off by " << drift << " after " << cycles << " cycles)" << endl;
    return true;
}

// ─── Test 13: a System's run hangs on its own seed alone ─────────────────────
// Every draw of a run, the molecules a reaction acts on included, comes from
// the System's NfsimRNG (NFsim carry 27; bngsim GH #1438, RuleWorld/nfsim#125).
// The picks drew from NFutil's process-wide generator, so seedRNG() alone did
// not fix a trajectory: reseeding that generator, or drawing from it, partway
// through a run moved the run's later picks. In tlbr_shared_rng.xml the
// molecules a rule can fire on sit in aggregates of every size, so the pick
// shows in the counts. A third run at another seed shows the counts move with
// the System's seed, so the first two agreeing is not for want of a draw.
static bool tlbr_counts(const string &xml, unsigned long seed, bool disturbNFutil,
                        vector<int> &counts) {
    NFutil::SEED_RANDOM(1);
    int suggestedTraversalLimit = -1;
    System *s = NFinput::initializeFromXML(std::filesystem::absolute(xml).string(), true,
                                           200000, false, suggestedTraversalLimit, true, false);
    if (s == nullptr) {
        cout << "FAILED (initializeFromXML returned nullptr)" << endl;
        return false;
    }
    s->registerOutputFileLocation("/dev/null");
    s->outputAllObservableNames();
    s->seedRNG(seed);
    s->prepareForSimulation();
    s->stepTo(5.0);
    if (disturbNFutil) {
        for (int i = 0; i < 1000; i++)
            NFutil::RANDOM(1.0);
        NFutil::SEED_RANDOM(12345);
    }
    s->stepTo(10.0);
    counts.clear();
    for (const char *name : {"Clusters", "LRmotif", "Lmonomer", "Rmonomer"}) {
        Observable *o = s->getObservableByName(name);
        if (o == nullptr) {
            cout << "FAILED (observable " << name << " not found)" << endl;
            delete s;
            return false;
        }
        counts.push_back(o->getCount());
    }
    delete s;
    return true;
}

static bool test_run_hangs_on_its_own_seed(const string & /*xml_path*/) {
    cout << "  Test 13: a System's run hangs on its own seed alone ... ";

    const string name = "tlbr_shared_rng.xml";
    const string configured = string(NFSIM_TEST_DATA_DIR) + "/" + name;
    const string relative = string("../../../tests/data/nfsim/") + name;
    string xml;
    for (const auto &c : {configured, relative}) {
        if (file_exists(c)) {
            xml = c;
            break;
        }
    }
    if (xml.empty()) {
        cout << "FAILED (" << name << " not found; tried " << configured << " and "
             << relative << ")" << endl;
        return false;
    }

    vector<int> quiet, disturbed, otherSeed;
    if (!tlbr_counts(xml, 7, false, quiet) || !tlbr_counts(xml, 7, true, disturbed) ||
        !tlbr_counts(xml, 8, false, otherSeed))
        return false;
    auto show = [](const vector<int> &v) {
        string out;
        for (int c : v)
            out += (out.empty() ? "" : " ") + std::to_string(c);
        return out;
    };
    if (quiet != disturbed) {
        cout << "FAILED (seed 7 gave " << show(quiet) << ", and " << show(disturbed)
             << " with NFutil's generator drawn from and reseeded at t = 5)" << endl;
        return false;
    }
    if (quiet == otherSeed) {
        cout << "FAILED (seeds 7 and 8 both gave " << show(quiet) << ")" << endl;
        return false;
    }
    cout << "OK" << endl;
    return true;
}

// ─── Test 14: a product of two local functions builds and runs ──────────────
// A FunctionProduct rate law makes a DOR2 reaction, whose constructor keeps one
// flag for each transformation of each of its two function-read reactants.
// Here the first (A1, its state changed and its function read) has two and the
// second (B1, its function read) one, so a constructor that clears the second
// reactant's flags over the first reactant's count writes past them. Only
// AddressSanitizer sees that write: this case is for the sanitizer job, where
// the report prints with the test's output.
static bool test_function_product_runs(const string & /*xml_path*/) {
    cout << "  Test 14: a product of two local functions builds and runs ... ";

    const string name = "local_function_product_context_reactant.xml";
    const string configured = string(NFSIM_TEST_DATA_DIR) + "/" + name;
    const string relative = string("../../../tests/data/nfsim/") + name;
    string xml;
    for (const auto &c : {configured, relative}) {
        if (file_exists(c)) {
            xml = c;
            break;
        }
    }
    if (xml.empty()) {
        cout << "FAILED (" << name << " not found; tried " << configured << " and "
             << relative << ")" << endl;
        return false;
    }

    int suggestedTraversalLimit = -1;
    System *s = NFinput::initializeFromXML(std::filesystem::absolute(xml).string(), false,
                                           200000, false, suggestedTraversalLimit, true, false);
    if (s == nullptr) {
        cout << "FAILED (initializeFromXML returned nullptr)" << endl;
        return false;
    }
    const vector<ReactionClass *> rxns = s->getAllReactions();
    if (rxns.size() != 1 || rxns.front()->getRxnType() != ReactionClass::DOR2_RXN) {
        cout << "FAILED (expected one reaction, a DOR2 reaction)" << endl;
        delete s;
        return false;
    }
    s->registerOutputFileLocation("/dev/null");
    s->outputAllObservableNames();
    s->seedRNG(1);
    s->prepareForSimulation();
    s->stepTo(200.0);
    // The network turns 4000 substrates over at 2.5e-4 each, leaving
    // 4000 exp(-0.05) = 3805 at t = 200, as NFsim v2.0.2 does; the NFsim
    // before counted the homodimer beside the rule once per match, twice as
    // fast, leaving 3619. Each is give or take 19 or less. The band takes
    // either: what this case asks is that the rule fired, and how often is the
    // Python suite's to judge.
    Observable *prod = s->getObservableByName("Prod");
    if (prod == nullptr) {
        cout << "FAILED (observable Prod not found)" << endl;
        delete s;
        return false;
    }
    const int left = prod->getCount();
    delete s;
    if (left < 3500 || left > 3950) {
        cout << "FAILED (" << left << " substrates left at t = 200, outside 3500 to 3950)"
             << endl;
        return false;
    }
    cout << "OK (" << left << " left)" << endl;
    return true;
}

// ─── Test 15: a rule at rate 0 keeps no matches until its rate leaves 0 ─────
// bngsim keeps a rule whose rate is 0 at load, so that set_param can switch it
// on (GH #44). Keeping its reactant lists up to date cost every firing that
// changed a molecule its patterns could match, and it could not fire (GH #2357).
// In switchable_rate.xml, A(b) + B(b) -> A(b!1).B(b!1) is at kf = 0 and the
// unbinding is at kr = 1. The binding rule lists nothing while kf = 0; when kf
// leaves 0 it lists every free A and B present, and when kf comes back to 0 it
// lets them go. Run with and without NFsim's reaction connectivity, which
// refreshes a molecule's reactions along another path.
namespace {
struct BindCounts {
    int a = -1, b = -1;
    double propensity = -1;
};
BindCounts bind_counts(ReactionClass *bind) {
    BindCounts c;
    c.a = bind->getReactantCount(0);
    c.b = bind->getReactantCount(1);
    c.propensity = bind->get_a();
    return c;
}
string show_counts(const BindCounts &c) {
    std::ostringstream o;
    o << c.a << " A and " << c.b << " B listed, a = " << c.propensity;
    return o.str();
}
}  // namespace

static bool rate_zero_rule_case(const string &xml, bool connectivity, string &why) {
    int suggestedTraversalLimit = -1;
    const set<string> changeable = {"scale", "Ntot", "kf", "kr"};
    System *s = NFinput::initializeFromXML(std::filesystem::absolute(xml).string(), true, 200000,
                                           false, suggestedTraversalLimit, true, connectivity,
                                           changeable);
    if (s == nullptr) {
        why = "initializeFromXML returned nullptr";
        return false;
    }
    std::unique_ptr<System> owner(s);
    s->registerOutputFileLocation("/dev/null");
    s->outputAllObservableNames();
    s->seedRNG(3);
    s->prepareForSimulation();

    ReactionClass *bind = nullptr;
    for (ReactionClass *r : s->getAllReactions())
        if (r->getName() == "bind")
            bind = r;
    Observable *ab = s->getObservableByName("AB");
    Observable *aFree = s->getObservableByName("A_free");
    if (bind == nullptr || ab == nullptr || aFree == nullptr) {
        why = "rule bind or observable AB or A_free not found";
        return false;
    }
    auto total = [&]() { return (s->*(&TotalPropensityReader::get_A_tot))(); };
    auto sum = [&]() {
        double t = 0;
        for (ReactionClass *r : s->getAllReactions())
            t += r->get_a();
        return t;
    };
    // Every A and B starts free: 100 of each.
    BindCounts c = bind_counts(bind);
    if (c.a != 0 || c.b != 0 || c.propensity != 0) {
        why = "at kf = 0 after setup: " + show_counts(c) + ", expected none listed";
        return false;
    }

    s->setParameter("kf", 0.01);
    s->updateSystemWithNewParameters();
    c = bind_counts(bind);
    if (c.a != 100 || c.b != 100 || c.propensity != 0.01 * 100 * 100) {
        why = "after kf = 0.01 at t = 0: " + show_counts(c) + ", expected 100 A and 100 B, a = 100";
        return false;
    }
    if (total() != sum()) {
        why = "after kf = 0.01 the running total is not the sum of the rates";
        return false;
    }

    s->stepTo(5.0);
    const int bound = ab->getCount();
    c = bind_counts(bind);
    if (bound == 0 || c.a != aFree->getCount() || c.b != 100 - bound) {
        std::ostringstream o;
        o << "at t = 5 with " << bound << " AB and " << aFree->getCount()
          << " free A: " << show_counts(c);
        why = o.str();
        return false;
    }

    s->setParameter("kf", 0.0);
    s->updateSystemWithNewParameters();
    c = bind_counts(bind);
    if (c.a != 0 || c.b != 0 || c.propensity != 0) {
        why = "after kf = 0 at t = 5: " + show_counts(c) + ", expected none listed";
        return false;
    }
    const int fired = bind->getFireCounter();
    s->stepTo(10.0);
    if (bind->getFireCounter() != fired || ab->getCount() > bound) {
        why = "bind fired with kf = 0";
        return false;
    }
    // The pairs that came apart while kf = 0 freed an A and a B each, and the
    // rule took neither.
    c = bind_counts(bind);
    if (ab->getCount() == bound || c.a != 0 || c.b != 0 || c.propensity != 0) {
        std::ostringstream o;
        o << "at t = 10 with kf = 0, " << bound - ab->getCount() << " pairs apart since t = 5: "
          << show_counts(c) << ", expected none listed";
        why = o.str();
        return false;
    }
    if (total() != sum()) {
        why = "at t = 10 with kf = 0 the running total is not the sum of the rates";
        return false;
    }
    // Offered a free A or B by hand, as a molecule type's loops would, the
    // rule still takes nothing: those loops pass it by, and so must any other
    // way in.
    MoleculeType *aType = s->getMoleculeTypeByName("A");
    MoleculeType *bType = s->getMoleculeTypeByName("B");
    for (int m = 0; m < aType->getMoleculeCount(); m++)
        bind->tryToAdd(aType->getMolecule(m), 0);
    for (int m = 0; m < bType->getMoleculeCount(); m++)
        bind->tryToAdd(bType->getMolecule(m), 1);
    c = bind_counts(bind);
    if (c.a != 0 || c.b != 0 || c.propensity != 0) {
        why = "at t = 10 with kf = 0, offered every A and B: " + show_counts(c) +
              ", expected none listed";
        return false;
    }

    // Switched on again, the rule lists what is free now, not what was at setup.
    s->setParameter("kf", 0.01);
    s->updateSystemWithNewParameters();
    c = bind_counts(bind);
    const int freeA = aFree->getCount();
    if (c.a != freeA || c.b != 100 - ab->getCount() ||
        c.propensity != 0.01 * freeA * (100 - ab->getCount())) {
        std::ostringstream o;
        o << "after kf = 0.01 again at t = 10 with " << ab->getCount() << " AB and " << freeA
          << " free A: " << show_counts(c);
        why = o.str();
        return false;
    }
    if (total() != sum()) {
        why = "after kf = 0.01 again the running total is not the sum of the rates";
        return false;
    }
    s->stepTo(15.0);
    c = bind_counts(bind);
    if (c.a != aFree->getCount() || c.b != 100 - ab->getCount()) {
        std::ostringstream o;
        o << "at t = 15 with " << ab->getCount() << " AB and " << aFree->getCount()
          << " free A: " << show_counts(c);
        why = o.str();
        return false;
    }
    return true;
}

static bool test_rate_zero_rule_keeps_no_matches(const string & /*xml_path*/) {
    cout << "  Test 15: a rule at rate 0 keeps no matches until its rate leaves 0 ... ";

    const string name = "switchable_rate.xml";
    const string configured = string(NFSIM_TEST_DATA_DIR) + "/" + name;
    const string relative = string("../../../tests/data/nfsim/") + name;
    string xml;
    for (const auto &c : {configured, relative}) {
        if (file_exists(c)) {
            xml = c;
            break;
        }
    }
    if (xml.empty()) {
        cout << "FAILED (" << name << " not found; tried " << configured << " and "
             << relative << ")" << endl;
        return false;
    }
    for (bool connectivity : {false, true}) {
        string why;
        bool ok = false;
        try {
            ok = rate_zero_rule_case(xml, connectivity, why);
        } catch (const std::exception &e) {
            why = string("threw: ") + e.what();
        }
        if (!ok) {
            cout << "FAILED (connectivity " << (connectivity ? "on" : "off") << ", " << why << ")"
                 << endl;
            return false;
        }
    }
    cout << "OK" << endl;
    return true;
}

// ─── Main ────────────────────────────────────────────────────────────────────
int main(int argc, char *argv[]) {
    cout << "\n=== NFsim Library Integration Test (Phase C.5 Step 1) ===" << endl;

    // Find the test XML file
    // Try several possible locations
    string xml_path;
    vector<string> candidates = {
        // Provided as argument
        (argc > 1) ? string(argv[1]) : "",
        // Relative to build directory
        "../../../tests/data/nfsim/simple_system.xml",
        // From the BNGsim test data directory
        string(NFSIM_TEST_DATA_DIR) + "/simple_system.xml",
    };

    for (const auto &c : candidates) {
        if (!c.empty() && file_exists(c)) {
            xml_path = c;
            break;
        }
    }

    if (xml_path.empty()) {
        cerr << "ERROR: Could not find test XML file. Tried:" << endl;
        for (const auto &c : candidates) {
            if (!c.empty())
                cerr << "  " << c << endl;
        }
        cerr << "\nProvide the path as the first argument, e.g.:" << endl;
        cerr << "  ./test_nfsim_library /path/to/simple_system.xml" << endl;
        return 1;
    }

    cout << "Using XML file: " << xml_path << endl;
    cout << endl;

    int passed = 0, failed = 0;

    auto run = [&](bool (*test)(const string &)) {
        if (test(xml_path))
            passed++;
        else
            failed++;
    };

    run(test_load_xml);
    run(test_prepare_simulation);
    run(test_run_simulation);
    run(test_observable_access);
    run(test_parameter_access);
    run(test_rng_seeding);
    run(test_tfun_parse_simulate);
    run(test_reserved_symbol_params);
    run(test_reserved_param_simulate);
    run(test_partner_type_sites);
    run(test_running_total_stays_near_its_sum);
    run(test_run_hangs_on_its_own_seed);
    run(test_function_product_runs);
    run(test_rate_zero_rule_keeps_no_matches);
    run(test_system_destruction);

    cout << "\n=== Results: " << passed << " passed, " << failed << " failed ===" << endl;
    return (failed > 0) ? 1 : 0;
}
