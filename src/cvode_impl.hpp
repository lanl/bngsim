// What the default engine (src/cvode_simulator.cpp) and the held engine (the src/held_* files that
// step a model through CVODES; docs/development/held-engine.md lists them) both read:
// CvodeSimulator::Impl, the data CVODES' callbacks are given, and the constants and helpers of
// both. Not a public header.

#pragma once

#include "bngsim/atol_vector.hpp"
#include "bngsim/c_locale_numbers.hpp"
#include "bngsim/codegen_abi.hpp"
#include "bngsim/dq_jacobian.hpp"
#include "bngsim/dynamic_library.hpp"
#include "bngsim/functional_jac_scatter.hpp"
#include "bngsim/klu_ordering.hpp"
#include "bngsim/lapack_dense_linsol.hpp"
#include "bngsim/mir_jit.hpp"
#include "bngsim/mir_jit_cache.hpp"
#include "bngsim/mm_jacobian.hpp"
#include "bngsim/model.hpp"
#include "bngsim/nonneg_clamp.hpp"
#include "bngsim/platform_compat.hpp" // POSIX ssize_t shim for Windows (GH #150)
#include "bngsim/refusals.hpp"
#include "bngsim/result.hpp"
#include "bngsim/simulator.hpp"
#include "bngsim/sparse_jacobian.hpp"
#include "bngsim/sundials_guards.hpp"
#include "bngsim/types.hpp"
#include "bngsim/wallclock.hpp"
#include "crossing_record.hpp"
#include "cvodes_roundoff_steps.hpp" // CVODES' count of its t + h == t steps
#include "held_engine.hpp"
#include "integrator.hpp"
#include "solver_clock.hpp"

#include <cvodes/cvodes.h>
#include <nvector/nvector_serial.h>
#include <sundials/sundials_context.h>
#include <sundials/sundials_errors.h>
#include <sundials/sundials_logger.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>

#ifdef BNGSIM_HAS_KLU
#include <sunlinsol/sunlinsol_klu.h>
#include <sunmatrix/sunmatrix_sparse.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bngsim {

// Whether CVODE's last step spans `t`: CVodeGetDky's own test, fuzz and all,
// so true exactly where CVODE can interpolate to it (issue #1301).
inline bool inside_last_step(void *cvode_mem, sunrealtype t) {
    sunrealtype tn = 0.0;
    sunrealtype hu = 0.0;
    CVodeGetCurrentTime(cvode_mem, &tn);
    CVodeGetLastStep(cvode_mem, &hu);
    sunrealtype fuzz =
        100.0 * std::numeric_limits<sunrealtype>::epsilon() * (std::fabs(tn) + std::fabs(hu));
    if (hu < 0.0) {
        fuzz = -fuzz;
    }
    const sunrealtype tp = tn - hu - fuzz;
    const sunrealtype tn1 = tn + fuzz;
    return !((t - tp) * (t - tn1) > 0.0);
}

struct CvodeUserData;

struct HeldRestartLimit;

struct HeldRootRuntime;

class HeldSlides;

// ─── Non-finite witness (GH #336) ────────────────────────────────────────────
//
// A rate law evaluated outside its own domain — `ln` of a transiently-negative
// concentration, a fractional power of one — answers nan, and #310's contract is
// that such a nan is honest and stays one. What the user sees is the corrector
// giving up: `CVODE integration failed at t=... with flag=-4`, naming no time, no
// species and no rate law.
//
// The interpreted evaluator at least says something. Every registered ExprTk
// adapter carries issue #42's NonFiniteWarningSet, which prints
// `'ln(-1e-09)' returned nan` the moment it happens. The compiled path carries
// nothing — the emitted C calls libm's `log` directly — and that is the path a
// forward-sensitivity run *forces*, so the case where the diagnostic is most
// needed is the one that has none.
//
// Instrumenting the emitted C would put a finiteness test on the hot path of
// every rate law of every model. This does the same job from outside it, and
// costs a healthy solve nothing: the callbacks ALREADY scan their own output for
// non-finiteness (the GH #135 clamp retries), so all that is added is a copy of
// (t, y) the first time such a scan trips with no clamp left to try. Nothing is
// printed then — a step CVODE goes on to recover from must stay silent. Only if
// the integration fails is the witness state re-evaluated through the
// interpreted evaluator, which does carry the instrumentation, and the result
// appended to the exception message.
struct NonFiniteWitness {
    bool captured = false;
    const char *source = nullptr; // "The compiled RHS", "The Jacobian", ...
    double t = 0.0;
    std::vector<double> y;

    // What a sensitivity-RHS witness adds (issue #545), so the description can
    // name the column rather than advise constraining a species that is fine.
    // Left at these defaults by every other callback; see capture_sens_witness.
    int sens_column = -1;         // iS
    int sens_param = -1;          // plist[iS]; one past the last parameter for an IC column
    int sens_ic_index = -1;       // which initial-condition column, when it is one
    std::vector<int> sens_rows;   // species rows of that column that were non-finite
    int sens_dfdp_nonfinite = -1; // 1 the ∂f/∂p half is non-finite, 0 it is finite, -1 unknown
    // A slot inside its atol below 0 that the sensitivity RHS did not read at 0,
    // because an assignment put it there (issue #1470); -1 for none.
    int sens_assigned_in_band = -1;

    // First one wins: the earliest excursion is the one that explains the rest,
    // and re-capturing would keep overwriting it with the collapsed steps that
    // follow. Also what makes the sensitivity-RHS scan free after it trips.
    void capture(const char *src, double t_now, const double *y_ptr, int ns) {
        if (captured)
            return;
        captured = true;
        source = src;
        t = t_now;
        y.assign(y_ptr, y_ptr + ns);
    }
};

// The band the tolerance leaves a residual, from its n terms |∂g/∂x_j|·u_j,
// term(s) for s < n (issue #907): added in quadrature, which is what the WRMS
// error test bounds, |Σ_j ∂g/∂x_j·e_j| ≤ √N·sqrt(Σ_j (∂g/∂x_j·u_j)²), and not
// one by one, which let an observable over a thousand species carry a thousand
// atols. Scaled by the largest term, so that no square under- or overflows and
// a residual of one species reads |∂g/∂x|·u to the bit. A term that is not a
// finite number is returned as the sum was. Each term is asked for twice.
template <class TermFn> static double state_switch_band(std::size_t n, TermFn term) {
    double largest = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = term(i);
        if (!std::isfinite(v)) {
            double sum = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                sum += term(k);
            }
            return sum;
        }
        largest = std::max(largest, v);
    }
    if (!(largest > 0.0)) {
        return 0.0;
    }
    double squares = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double r = term(i) / largest;
        squares += r * r;
    }
    return largest * std::sqrt(squares);
}

// ─── Chattering state-switch roots held off the root search (issue #908) ─────
//
// A state that slides along a state-switch surface crosses it on most steps,
// each time inside the band the tolerance leaves the residual. Every crossing
// was located, returned and given the restart test, and every one was
// declined: up to 12 times the wall time of a run without these roots.
//
// A residual whose crossings are declined as unresolved on consecutive steps
// is HELD. CVODE is then shown min(1 - |g|/B, room) instead of g. B is a share
// of the band the restart test asks a crossing to clear, read where the state
// is. `room` is what is left of the box the hold was taken in: each species
// the residual reads may move from where it was by that share of its own
// tolerance band. A residual is held only where dg/dx, read across that box,
// keeps three quarters of what it is where the hold is taken, so that B stays
// under the restart test's band wherever the state may go. Both are
// continuous, so CVODE locates where either runs out. Inside, no root is located. The residual is
// not switched off; only its crossings inside the band are not stopped at.
//
// A residual that reads the time is never held: its g and its dg/dx move with
// the clock while the state stands still, which neither the band, measured
// once, nor the box can follow. A residual h(t)*(S - thr(t)) whose h fell a
// thousandfold inside a hold hid the crossing that opened a window, and the
// window came out 0 where it is 0.0134 (review of this fix).
//
// Those crossings are still tested. At every return while a residual is held
// (the band left, an output, a stop, another root), the step just taken is
// searched for a crossing of it on the interpolant, and one found is given
// the restart test there, as the root it would have been. An exact 0.0 is read
// as the root function reads one, through the issue #897 zero hold. If the
// test carries it, the run restarts at that crossing before anything at the
// return is taken, as at an unheld root. The crossing is bracketed by
// bisection, not by CVODE's own root search, so the restart lands within
// CVODE's root tolerance of where an unheld root restarts, not on its bits. Any restart, and
// leaving the band, releases the hold. What this cannot see is a crossing in an earlier step of the
// same stretch whose excursion leaves the band and comes back inside that one step: both ends of
// the step are inside the band, so the root search never sees the excursion. That is the shape #904
// records for a single comparison.
//
// A held slide no longer returns at every step, so its CVODE calls end on
// the batch limit as a run without these roots did, and CVODE logs each such
// end as an error. While a run holds a residual its error log goes to the null
// sink, as the sensitivity watch's does, and back where it was once nothing is
// held: a failure still throws, through the flag < 0 checks, with bngsim's own
// account of it.
struct StateSwitchHold {
    struct Term {
        int species = -1;
        double weight = 0.0; // kStateSwitchHoldShare * k_resolve * |dg/dx|
        double atol = 0.0;
        double x0 = 0.0;    // where dg/dx was measured
        double drift = 0.0; // how far x may move from x0: the box the hold was taken in
    };
    std::vector<char> held;
    std::vector<std::vector<Term>> terms;
    // Whether each residual reads the time, which rules a hold out.
    std::vector<char> reads_time;
    // How far each held residual's crossings have been searched and tested.
    std::vector<double> tested_to;
    double rtol = 0.0;
    // The run's tracking atol, which the band reads where it is on (issue #907).
    // Held by value: inactive (empty) until run() copies the run's in.
    AtolTracking tracking;
    int n_held = 0;
    // The run's logger, while a hold has its error log in the null sink.
    SUNLogger muted = nullptr;
    // Set while the root function is asked for the residuals themselves (the
    // sign probe of land_clock_on_threshold) rather than by CVODE.
    bool probe = false;
    // How many steps in a row have had an unresolved, declined crossing of
    // each residual, and CVODE's count of steps at the last one.
    std::vector<int> run;
    std::vector<long> last_step;

    // ─── A held slide, stepped along its surface ───────────────────────────
    //
    // Held, a slide's roots are off, but its rate law still turns on every
    // side of the surface CVODE asks it at. The Newton iterates of a step
    // land on both sides, three steps in four failed to converge, and the
    // steps shrank to the tolerance's own scale. #908's clock sweep took
    // 34,000 steps at rtol 1e-3 and 34 million at 1e-6, 91 s for three
    // species, and at the default 1e-8 it does not finish.
    //
    // So a residual the state slides along is stepped as Filippov's sliding
    // mode, the limit that chatter converges to as its steps shrink: the
    // rate law is the blend (1 - w)·f_lo + w·f_hi of its two branches, with
    // w = a_lo / (a_lo - a_hi), where a_lo and a_hi are dg/dt on the side
    // where g < 0 and where g > 0. That keeps dg/dt at 0, so the state stays
    // on the surface and moves along it as the chatter's average does: a
    // species whose rate one branch alone has gains it for the share of the
    // time the chatter spends on that side. Each side's flow is read at the
    // state's projection onto the surface, moved `offset` past it along the
    // species that moves g most (`axis`), so the blend is the same field
    // wherever on that line the state is. A residual that reads the time
    // adds its dg/dt at the state, so a moving surface is followed.
    //
    // A residual is slid along where it is a slide: the flow on each side
    // carries the state onto the surface, by more than rounding, and is the
    // same, to a quarter, read at the offset and at twice it. A state that
    // rests beside a surface, or one on an unstable one, has a flow that falls
    // with the distance; a graze has none. Those are held as before. It is
    // asked where the crossings would have held the residual (the same
    // declines in a row), and where a run has spent its steps failing or
    // hardly moving the time with no crossing to show for it (run()'s
    // slide_from_a_crawl). The state is put onto the surface, along the axis,
    // and the run restarts there, sliding.
    //
    // The slide ends where either inward flow runs out, or where g is past
    // the restart test's bar: CVODE is shown the lesser of the two flows, as
    // a share of what it was when the slide began, and 1 - |g|/bar, and
    // locates the first to reach 0. The step over that end is taken again up
    // to it, still sliding, and the run restarts there on the rate law as it
    // is. Any other restart lets the slide go too. Only a run without
    // sensitivities holds, so none slides.
    //
    // Several residuals may be slid along at once (issue #1623), kMostSlides
    // at most, where the slides are apart: neither's jump across its surface
    // moves the other's dg/dt (kSlidesApart). Each is blended as above with
    // the others' rate laws as the state has them, and the right-hand side is
    // the sum of the blends less the rate law itself once for each blend past
    // the first: each branch pair is blended once, and what no slide jumps is
    // the rate law's own. One held as before beside another slid along
    // chattered on every Newton iterate of every step: two slides in the
    // same run took 500,716 steps at rtol 1e-4 and did not finish in 60 s at
    // 1e-6. A restart that starts a slide or ends one carries the others
    // across it.
    struct HeldSlide {
        int j = -1; // the residual slid along, or -1
        int g_idx = -1;
        std::vector<int> species;
        std::vector<double> grad; // signed dg/dx, by species index, at the last return
        int axis = -1;
        double offset = 0.0; // how far past the surface each side's flow is read, in g
        double bar = 0.0;
        double flow = 0.0; // the lesser inward flow where the slide began
        bool reads_time = false;
        // The run's right-hand side (its interpreted or compiled body), and
        // scratch the side readings use; run() owns the vectors.
        int (*body)(sunrealtype, N_Vector, N_Vector, void *) = nullptr;
        N_Vector x_side = nullptr;
        N_Vector f_lo = nullptr;
        N_Vector f_hi = nullptr;
        // Set while f_lo holds this slide's blend, inside one held_slide_rhs.
        mutable bool blended = false;
    };
    // The slides stepped along, and the one takes_a_slide has just read,
    // which start_slide puts among them.
    std::vector<HeldSlide> slides;
    HeldSlide slide;
    const HeldSlide *slid(int j) const {
        for (const HeldSlide &one : slides) {
            if (one.j == j) {
                return &one;
            }
        }
        return nullptr;
    }
    HeldSlide *slid(int j) {
        for (HeldSlide &one : slides) {
            if (one.j == j) {
                return &one;
            }
        }
        return nullptr;
    }

    void mute(SUNLogger logger) {
        if (muted == nullptr && logger != nullptr) {
            SUNLogger_SetErrorFilename(logger, bngsim::null_device);
            muted = logger;
        }
    }
    // Back where SUNDIALS sends errors by default.
    void unmute() {
        if (muted != nullptr) {
            const char *own = std::getenv("SUNLOGGER_ERROR_FILENAME");
            SUNLogger_SetErrorFilename(muted, own != nullptr && *own != '\0' ? own : "stderr");
            muted = nullptr;
        }
    }

    void release_all() {
        std::fill(held.begin(), held.end(), 0);
        std::fill(run.begin(), run.end(), 0);
        n_held = 0;
        slide.j = -1;
        slides.clear();
        unmute();
    }

    // What CVODE is shown for held residual j, of value g at x.
    double shown(std::size_t j, const double *x, double g) const {
        if (!std::isfinite(g)) {
            return g;
        }
        const std::vector<Term> &held_terms = terms[j];
        double room = 1.0;
        for (const Term &k : held_terms) {
            room = std::min(room, 1.0 - std::fabs(x[k.species] - k.x0) / k.drift);
        }
        const double band = state_switch_band(held_terms.size(), [&](std::size_t s) {
            const Term &k = held_terms[s];
            return k.weight * tolerance_unit(tracking, rtol, k.atol,
                                             static_cast<std::size_t>(k.species), x[k.species]);
        });
        if (!(band > 0.0)) {
            return -1.0;
        }
        return std::min(1.0 - std::fabs(g) / band, room);
    }
};

// ─── A step across a pole (issue #1339) ──────────────────────────────────────
//
// A quotient N/D of the right-hand side whose denominator reads the state has a
// pole where D is 0 (PoleGuard). A run carried to it ends there, and CVODE need
// not land on it to pass it: its steps straddle it, from a state where D is
// small and of one sign to one where it is of the other and the law is finite
// again. X' = 10·X/(1 + X) - 1e-6 from X = 0, whose solution reaches the pole
// at X = -1 by t = 1.51 and ends there, came back X(3) = -6.5e16 on the
// difference-quotient Jacobian and +2.0e26 on the closed-form one, with no
// error. Nothing it evaluated was non-finite, so neither the GH #135 clamp nor
// the refusal of a run carried onto a pole (followed_below_zero, #1354) saw it.
//
// So D's sign is read at the end of each step CVODE accepts, in the order of
// time. Where it changes between two of them, D is 0 on the step between, and
// the run is refused if a rate law that reads the quotient grows without bound
// there (pole_crossed): it stepped across a pole of the right-hand side. A zero
// of D need not be one. A gating rate's V + 55 is 0 where its
// 1 - exp(-(V + 55)/10) is, and k·S·(1 - P/(S·Keq)) and 1/(1 + (K/S)^2) stay
// finite as S nears 0; there the run goes on. Reading the numerator's sign at
// the step's two ends in its place missed S/(Km + S) with a small Km, whose S
// changed sign with Km + S, and refused 1/(1 + (K/S)^2), whose 1 did not.
//
// A sign counts where the run resolves it: where it holds with each slot
// anywhere within the run's tolerance of its value (1/ewt, CVODE's own
// rtol·|x| + atol), as interval arithmetic shows (pole_resolved_sign). A
// species depleted to rounding noise dithers about 0 where the exact solution
// keeps it above: Keq·FBP below DHAP·GAP in an aldolase law changed sign where
// FBP was -7e-17 at atol 1e-9 (MODEL2112290001), and a run whose trajectory
// was right was refused. So a change of D's sign inside that box is held,
// against the sign before it, until D leaves the box on the other side (a
// crossing) or comes back (none). Past the pole of the run above X was
// -1.00004, 40 tolerances beyond it.
//
// A D is read only where the state has left a box it is shown to keep its sign
// in, by interval arithmetic (pole_certify): a model's denominators are mostly
// far from 0, and the steps inside such a box cost a scan of the slots D
// reads. Most keep a sign wherever the species they read are at or above 0
// (Km + S, 1 + X, with Km > 0), and their box is that orthant; one that does
// not (K - S, a rate-rule variable, a conserved total less its parts) gets a
// box about the state it is read at, where one is shown and not soon left.
// The programs are read as one graph (PolePlan), each operation once wherever
// they share it, and one of parameters alone once a restart: their rate laws
// inlined, a glycolysis model's twenty quotients ran to 4,300 operations, and
// read one by one at each step, three of them made a compiled run twice as
// long. Primed where CVODE has taken no step since it was (re)initialized: the
// run's start, and each restart, whose state and parameters an event may have
// moved.
//
// The watch is the run's error-weight function (cvode_run_ewt), which CVODE
// calls with the state at the end of each step it accepts, before it takes the
// next, and at its start. It sets the weights as CVODE's own rule does, by the
// same N_Vector operations in the same order (RunErrorWeights::at), so a run
// that crosses no pole takes the steps it took unwatched, to the bit; and it
// costs nothing at an output time, which a root, read there too, did: a root
// that never fired made a compiled run with 1,001 rows a fifth slower. The
// refusal is that function failing, which ends the CVode call at once
// (CV_ILL_INPUT), with the reason in `refusal`. A step past the last row, or
// past an event that ends its segment, is not read: a crossing inside it, with
// the row or the event too, is not seen (near a pole CVODE's steps are tiny).

// What the watch reads of a model's guards, the same at each run, and built
// once for the guards the model has (CvodeSimulator::Impl::pole_plan_now). Per
// guard, the slots its denominator reads that the run moves (not fixed); and
// the slots any guard's program reads.
struct PolePlan {
    std::vector<std::vector<int>> moving;
    std::vector<int> touched;
    // The guards' programs as the watch reads them (pole_lower), as one graph
    // (pole_graph_add): each operation a node, once wherever two programs, or
    // two places in one, compute it, its operands before it; and whether a node
    // reads constants and parameters alone (fixed). Per guard: the roots of its
    // two programs, and the nodes each reads but the fixed ones, in order.
    struct Node {
        int kind;
        int index;
        double value;
        int a;
        int b;
    };
    std::vector<Node> nodes;
    std::vector<char> node_fixed;
    std::vector<int> num_root;
    std::vector<int> den_root;
    std::vector<std::vector<int>> num_reads;
    std::vector<std::vector<int>> den_reads;
    // Per guard, the rate of each reaction that reads its quotient
    // (PoleGuard::rates) as a root of the graph and the nodes it reads, -1 and
    // none for one that is no program; and the slots any guard's programs or
    // rates read, which the watch keeps the last point's values of.
    std::vector<std::vector<int>> rate_root;
    std::vector<std::vector<std::vector<int>>> rate_reads;
    std::vector<int> kept;
    // Whether any program reads the time (PoleGuardOp::Time), which the watch
    // reads as the slot after the last species: a point is then the kept
    // slots of the state with the time after them (pole_watch_point).
    bool reads_time = false;
};

// A run's error-weight rule, as CVODE's own would apply it: rtol·|y| plus
// `atol`, or the vector `vabstol` where there is one, with `atolmin0` where an
// atol is 0; or the tracking rule (issue #213) where `tracking` is set. For a run
// whose error-weight function is bngsim's (cvode_run_ewt).
struct RunErrorWeights {
    double rtol = 0.0;
    double atol = 0.0;
    N_Vector vabstol = nullptr;
    bool atolmin0 = false;
    const AtolTracking *tracking = nullptr;
    N_Vector scratch = nullptr;

    RunErrorWeights() = default;
    RunErrorWeights(const RunErrorWeights &) = delete;
    RunErrorWeights &operator=(const RunErrorWeights &) = delete;
    ~RunErrorWeights() {
        if (vabstol != nullptr)
            N_VDestroy(vabstol);
        if (scratch != nullptr)
            N_VDestroy(scratch);
    }
    // The tolerances, as apply_cvode_tolerances was given them, of a run on states like `y`.
    void set(const AtolTracking &tracked, N_Vector y, double rel, double abs,
             const std::vector<double> &abs_v);
    // The weights at y into ewt. 0, or what CVODE takes for a failure.
    int at(N_Vector y, N_Vector ewt);
};

struct PoleGuardWatch {
    const NetworkModel *model = nullptr;
    void *cvode_mem = nullptr;
    RunErrorWeights weights;
    // What it reads of the model's guards (PolePlan).
    const PolePlan *plan = nullptr;
    // nonneg_clamp_mask_of(model): the slots rounding alone takes below 0.
    std::vector<char> mask;
    // Per guard, its denominator's sign at the last point read, 0 for none.
    std::vector<signed char> last;
    // The value of each node of the plan's graph, and the point it holds it
    // for, numbered by `clock`: a node of constants and parameters alone is
    // valued where the watch is primed, any other once at a point, as a guard
    // first asks for it.
    std::vector<double> node_value;
    std::vector<std::uint64_t> node_at;
    std::uint64_t clock = 0;
    // Each node's interval, where the watch last bounded one (pole_graph_interval).
    std::vector<std::pair<double, double>> node_iv;
    // A bound on the rounding error of each node's value, and the point it
    // holds it for (pole_graph_error).
    std::vector<double> node_err;
    std::vector<std::uint64_t> node_err_at;
    // Per guard: the box its denominator is shown to keep `last`'s sign in (a
    // bound on each moving slot it bounds), with that sign, 0 for no box; the
    // sign it keeps wherever the masked slots are at or above 0, 0 for none;
    // after a box could not be shown, or was soon left, the points to wait
    // before trying again and the wait after that; and the point its box was
    // shown at (`checks` then, -1 for the orthant). `checks`: the points read.
    struct Bound {
        int slot;
        double lo;
        double hi;
    };
    std::vector<std::vector<Bound>> region;
    std::vector<signed char> region_sign;
    std::vector<signed char> orthant;
    std::vector<int> cert_skip;
    std::vector<int> cert_wait;
    std::vector<long> cert_at;
    long checks = 0;
    // The values at the last point of the slots the plan keeps.
    std::vector<double> last_y;
    double last_t = std::numeric_limits<double>::quiet_NaN();
    // The point CVODE asks about, where a program reads the time
    // (pole_watch_point).
    std::vector<double> point;
    // Per guard, while its denominator reads a sign other than `last` that the
    // run does not resolve: set, with the point before the first such one (its
    // time, D there, and the state there in the slots the plan keeps).
    std::vector<char> pending;
    std::vector<double> then_t;
    std::vector<double> then_d;
    std::vector<std::vector<double>> then_y;
    bool primed = false;
    // A point on a step, where pole_crossed reads the programs, and the point
    // on it where a denominator is 0.
    std::vector<double> on_step;
    std::vector<double> zero;
    // Each slot's interval in the box a bound is read over (pole_resolved_sign,
    // pole_certify), and its tolerance, from the error weights at a point where
    // a guard is read.
    std::vector<std::pair<double, double>> box;
    std::vector<double> tol;
    std::string refusal;

    PoleGuardWatch() = default;
    PoleGuardWatch(const PoleGuardWatch &) = delete;
    PoleGuardWatch &operator=(const PoleGuardWatch &) = delete;
};

// The part of a sensitivity run's absolute tolerances that follows the state, step
// by step (issue #2484; see kSensStateShare).
struct LiveSensTolerances {
    void *cvode_mem = nullptr;
    RunErrorWeights weights; // the state's, which the same function sets
    // Per column, what |y_i| is multiplied by: kSensStateShare·rtol/|p|, or 0 where the column
    // follows nothing (an initial value's, or a parameter's at 0).
    std::vector<double> share;
    NVectorArrayGuard *floors = nullptr; // SensitivityState::abstolS, which it never goes under
    NVectorArrayGuard atolS;             // what CVODES is given
};

struct CvodeUserData {
    NetworkModel *model;
    // The run's wall-clock budget, read from the right-hand side once every
    // kRhsCallsPerBudgetRead calls (issue #1838; see check_inside_call), and
    // the calls since the run began. Inactive, and never read, unless the run
    // has a timeout.
    WallClockBudget budget{0.0};
    unsigned int rhs_calls = 0;
    // The largest |x| of each species at any state the right-hand side is
    // asked at, where a run keeps it (issue #1025): an error made where a
    // species was large is carried to where it is small, between outputs as
    // much as at them. Null where nothing reads it.
    std::vector<double> *x_max = nullptr;
    // Code-generated RHS function pointer.
    // If non-null, used instead of model->compute_derivs().
    // The codegen function reads parameters from param_values.
    using CodegenRhsFn = bngsim::CodegenRhsFn;
    CodegenRhsFn codegen_fn = nullptr;
    void *codegen_dl_handle = nullptr; // dlopen handle (for cleanup)
    // Struct expected by codegen: first field is double* param_values.
    // Points into the model's live parameter values.
    double *codegen_param_values = nullptr;

    // Pre-built struct passed to the codegen RHS/Jacobian .so on every
    // callback. All three fields are run-invariant, so run() populates this
    // once and the callbacks pass &codegen_so_data instead of reconstructing
    // it on each invocation (GH #77).
    CodegenUserDataForSO codegen_so_data{};

    // Code-generated sensitivity RHS function pointer.
    // CVSensRhs1Fn-compatible: (Ns, t, y, ydot, iS, yS, ySdot, user_data, tmp1, tmp2)
    // The codegen .so expects a CodegenSensUserData struct as user_data,
    // which we build on the stack in the callback wrapper.
    using CodegenSensRhsFn = bngsim::CodegenSensRhsFn;
    CodegenSensRhsFn codegen_sens_fn = nullptr;
    // Companion to the above: Σ|term| per row of the ∂f/∂p column, for the
    // issue #177 sensitivity roundoff floor. Emitted by the same generator, so
    // non-null exactly when codegen_sens_fn is — except against a .so built
    // before emitter v28, where it is null and the floor stays as it was.
    using CodegenSensTermScaleFn = bngsim::CodegenSensTermScaleFn;
    CodegenSensTermScaleFn codegen_sens_term_scale_fn = nullptr;
    // plist for sensitivity codegen (maps iS → param index)
    int *codegen_plist = nullptr;
    int codegen_n_sens = 0;
    // Issue #545: the comoving counterparts of the two functions above, and the plist
    // they read — per column, the comoving case it integrates, or -1 for a column
    // that is plain S. Null while the run keeps every column plain.
    CodegenSensRhsFn codegen_sens_comoving_fn = nullptr;
    CodegenSensTermScaleFn codegen_sens_term_scale_comoving_fn = nullptr;
    int *comoving_plist = nullptr;

    // Code-generated dense analytical Jacobian function pointer (GH #76 Task 4).
    // If non-null AND the model's analytical Jacobian is complete, the dense
    // Jacobian dispatch prefers this compiled mirror of fill_dense_analytical_
    // jacobian over the interpreted cvode_analytical_dense_jac. jac is the n×n
    // column-major SUNDenseMatrix data; the emitted C memsets it itself. Reads
    // params from the same CodegenUserDataForSO the RHS uses.
    using CodegenJacFn = bngsim::CodegenJacFn;
    CodegenJacFn codegen_jac_fn = nullptr;

    // Code-generated *sparse* (CSC) analytical Jacobian function pointer (GH
    // #162). The compiled mirror of NetworkModel::fill_sparse_analytical_jacobian:
    // it fills the nnz-length CSC value array (jac_data[data_idx]) rather than an
    // n×n dense buffer, so it is the only viable compiled Jacobian for the large
    // sparse/KLU models that route to the KLU solver. When non-null AND the model
    // is sparse-routed with a complete analytical Jacobian, the KLU Jacobian
    // dispatch prefers it over the interpreted cvode_analytical_jac. The emitted C
    // memsets the value array itself; the CSC structure (col_ptrs/row_indices) is
    // reinstalled by the C++ callback. Reads params from the same
    // CodegenUserDataForSO the RHS uses.
    using CodegenJacSparseFn = bngsim::CodegenJacSparseFn;
    CodegenJacSparseFn codegen_jac_sparse_fn = nullptr;

    // Code-generated observable/expression output evaluator (GH #136). When
    // non-null, the warm recording loop calls this compiled function once per
    // output row to fill obs_out[N_OBS] and func_out[N_FUNC] — replacing the
    // interpreted update_observables() + evaluate_functions() pass that
    // dominated wall time on large models. Reads params from the same
    // CodegenUserDataForSO the RHS uses (so on the warm path, where params are
    // constant, the buffer is always current). Null ⇒ interpreted recording.
    using CodegenOutputsFn = bngsim::CodegenOutputsFn;
    CodegenOutputsFn codegen_outputs_fn = nullptr;

    // Code-generated observable + expression output-sensitivity evaluator (GH
    // #198). When non-null, the cold (CVODES sensitivity) recording loop calls
    // this once per output row to fill func_sens_out[c*N_FUNC + m] = d func_m/dθ_c
    // (and obs_sens_out when non-NULL) from the per-column state sensitivities,
    // via the chain rule over the same expression graph the value codegen uses.
    // state_sens[c] is the c-th yS column (parameter-axis dx/dp columns then
    // IC-axis dx/dY(0) columns); plist[c] is the differentiated parameter index
    // for a parameter column (>= N_PARAMS for an IC column, which skips the
    // parameter term). Null ⇒ no expression output sensitivities (blocks stay
    // empty; an expression: selector raises). Reads params from the same
    // CodegenUserDataForSO the RHS uses.
    using CodegenOutputSensFn = bngsim::CodegenOutputSensFn;
    CodegenOutputSensFn codegen_output_sens_fn = nullptr;

    // Tracking absolute tolerance (issue #213). Inactive (an empty ceiling) for
    // every run that does not ask for it. When active, CVODE calls
    // cvode_tracking_ewt below at every step and that reads this — so it is
    // held BY VALUE here rather than pointed at, because the two setup paths
    // have different lifetimes for their option structs and only the user data
    // is guaranteed to outlive the integration on both.
    AtolTracking atol_tracking;

    // JAX AD Jacobian callback.
    // Stored here so the CVODE Jacobian callback can access it.
    std::function<void(double, const double *, double *, int)> jax_jac_fn;

    // What that callback threw, if it threw (GH #566). SUNDIALS is C, and an
    // exception unwinding through its frames is undefined behaviour, so the
    // callback below catches everything, parks it here and returns the failure
    // code CVODE understands. run() rethrows it in place of the integration
    // error, which is a description of the symptom rather than of the cause.
    std::exception_ptr jax_jac_error;

    // The same for every other callback that evaluates the model (issue #589):
    // the RHS, the codegen RHS and sensitivity RHS, the Jacobians and the event
    // root function. A rate law may refuse rather than answer (mratio does, and
    // the rate kernel does for a reaction whose rate parameter never resolved),
    // and those refusals are C++ exceptions raised inside a SUNDIALS callback.
    // guard_cvode_callback parks the first one here and returns the
    // unrecoverable-failure code; the failure path rethrows it.
    std::exception_ptr callback_error;

    // CVODES sensitivity parameter array.
    // When sensitivities are active, CVODES perturbs sens_p[plist[i]] and
    // calls the RHS. The RHS must read parameters from this array, not from
    // the model's internal storage. We sync model params from this array
    // before each compute_derivs() call.
    double *sens_p = nullptr; // pointer to sens_p vector (owned by run())
    int n_params = 0;         // number of parameters in sens_p

    // sens_p as set up, before any probe (issue #690). CVODES restores the
    // entry it perturbed in sens_p itself, but the RHS callbacks mirror sens_p
    // into the model's parameters and the codegen buffer, and nothing mirrored
    // the restore back. So between probes the model held p - delta for the last
    // sensitivity parameter, and every reader outside the RHS (output rows,
    // recorded functions, event triggers and assignments, the state written back
    // after the run) saw the probed value. The callbacks now put these back
    // whenever their sync moved a parameter off them.
    const double *sens_p_nominal = nullptr;
    bool params_off_nominal = false;

    // Every parameter's value at the nominal point with its derived parameters
    // re-derived, captured on the first RHS call that is not a probe. From then
    // on the sensitivity sync (sync_sens_params) copies it in on every call that
    // is not a probe, and the restore after a probe copies it back, instead of
    // re-deriving every derived parameter each time, which on a model with
    // hundreds of them is most of an RHS call's cost. Only when
    // snapshot_restore_ok: every attached derived parameter reads nothing but
    // parameters, so re-deriving at the nominal point always reproduces these
    // values bit for bit (one that calls a built-in the check does not list,
    // such as `erf`, keeps the re-derivation; a `time()`-reading one is refused
    // at build).
    bool snapshot_restore_ok = false;
    std::vector<double> params_nominal_snapshot;

    // With a snapshot, a probe of sensitivity parameter p re-derives only
    // probe_dependents[p]: the attached derived parameters that read p, directly
    // or through another derived parameter, in derivation order. Every other
    // derived parameter's inputs are at the nominal point, so its value is the
    // snapshot's. probe_fast[p] says p may take that path; it is 0 for a
    // derived p, which takes the full re-derivation, held at its probe value.
    std::vector<std::vector<int>> probe_dependents;
    std::vector<char> probe_fast;

    // Switch-time parameters held at their nominal value against CVODES'
    // finite-difference sensitivity probe (issue #48). Non-null only when a
    // fitted switch time was detected; sized n_params, 1 = pinned.
    //
    // A switch time enters f ONLY through an `if()` condition, so ∂f/∂p ≡ 0
    // inside every branch and the parameter's whole gradient is the jump applied
    // at the crossing. But when the model has no analytic sensitivity RHS (any
    // non-Elementary reaction — which every `if()`-gated rate law is), CVODES
    // falls back to its internal FD and perturbs the parameter by
    // √rtol·|p| ≈ 1e-5·|p|. That MOVES the switch, so the perturbed RHS carries
    // the kink a finite distance from t* and the solver hits it while still
    // approaching the stop time: error control then collapses h to ~1e-16 and
    // the run stalls at mxstep, exactly the issue #48 symptom. Pinning makes the
    // probe return f(p) − f(p) = 0 — the true ∂f/∂p in the branch interior — and
    // leaves the kink where the model actually puts it. The state RHS is
    // unaffected: outside a probe sens_p already holds the nominal value.
    //
    // Correct only for a parameter that appears solely in conditions; the Python
    // detector verifies that and refuses rather than pin a parameter whose
    // in-branch ∂f/∂p is genuinely non-zero.
    const char *sens_param_pinned = nullptr;
    const double *sens_param_nominal = nullptr;

    // Nonnegative-clamped copy of the integrator state for RHS evaluation (GH
    // #135). Lazily sized to n_species on first RHS callback. Concentrations are
    // physically nonnegative, but CVODE's predictor can push a zero-pinned fast
    // species slightly negative, where a fractional-power / sqrt / log rate law
    // evaluates to NaN; the RHS is evaluated at the clamped state so it stays
    // finite there. A no-op (numerically identical) wherever the state is already
    // nonnegative.
    std::vector<double> rhs_nonneg_scratch;
    // Whether the callbacks retry there at all. Off where a steady state is marched to (issue
    // #2060, HeldStepper): the state a march ends at is read as it stands, so a march that went on
    // through states its rates cannot be read at would end at one of them. CVODE is then given what
    // was read, and fails the step.
    bool clamp_retries = true;
    // Which state slots that clamp may touch (issue #706): 1 for a component
    // that is a concentration by construction, 0 for one that may be negative
    // by design. Built on first use from the model, which a run does not
    // restructure; see clamp_state_nonneg.
    std::vector<char> rhs_nonneg_mask;
    // The retry's narrowed readings (issue #1661, read_narrowed): the slots each
    // row of f reads, built once from the sparsity pattern of `clamp_rows_model`;
    // the rows the reading being retried has not finite; the slots they read.
    SlotsReadByRow clamp_rows;
    const NetworkModel *clamp_rows_model = nullptr;
    std::vector<char> clamp_bad_rows;
    std::vector<char> clamp_read_scratch;
    // The slots the narrowed reading has put back in this run, which it puts
    // back at any depth from then on (restore_where_finite); cleared with the
    // tolerances.
    std::vector<char> clamp_kept;
    // What that clamp weighs a negative component against where it reads a pole
    // (see spare_at_pole): the run's atol per slot, set with the tolerances,
    // and the solver it asks for the state a step started from. clamp_far marks
    // the slots that state has far below 0 (clamp_far_any: any), clamp_start
    // holds it.
    std::vector<double> clamp_atol;
    void *clamp_cvode_mem = nullptr;
    std::vector<char> clamp_far;
    std::vector<double> clamp_start;
    bool clamp_far_any = false;
    // Any of them at a pole (kAtPole), which ends the run (followed_below_zero);
    // one carried to an overflow (kCarriedToOverflow) only cuts the step.
    bool clamp_at_pole_any = false;
    // Why followed_below_zero ended the run, for its failure message; empty
    // until it does.
    std::string below_zero_refusal;

    // Colored finite-difference Jacobian scratch (T4). cvode_colored_jac is
    // called once per Jacobian evaluation and otherwise heap-allocated three
    // length-n_species vectors on every call. These persist them across calls:
    // setup_linsol_and_jac sizes them to n_species exactly when the colored-FD
    // Jacobian callback is selected, so the callback re-uses them with zero
    // per-eval allocation. Empty (and untouched) for analytical / dense / codegen
    // Jacobian paths, which allocate nothing per call already.
    std::vector<double> colored_jac_y_pert;
    std::vector<double> colored_jac_fy_pert;
    std::vector<double> colored_jac_h_vals;
    // The rows colored_fd_jacobian's jump test evaluates (issue #1002), 4·ns.
    std::vector<double> colored_jac_jump_rows;
    // f at the unperturbed state from the function the columns are differenced
    // on, where CVODE's own f came from the compiled right-hand side (#1254).
    std::vector<double> colored_jac_f_base;

    // bngsim's own dense difference quotient (issue #1002), installed where
    // CVODE's would run: the solver it reads the error weights and step from,
    // the right-hand side CVODE was initialised with, and the rows its jump
    // test evaluates.
    void *dq_cvode_mem = nullptr;
    CVRhsFn dq_rhs = nullptr;
    // The right-hand-side evaluations a Jacobian is formed from (issue #1333):
    // the dense quotient's, its jump test's side points, and the colored
    // quotient's. CVODE's own count (n_rhs_evals) has none of them. Points at
    // the run's counter on Impl; null where nothing counts.
    long *jac_rhs_evals = nullptr;
    std::vector<double> dq_scratch;
    bool dq_debug = false;

    // Chatter guard (GH #95): per-event "dormant" flags, or null. A non-null
    // pointer addresses an array of length n_events; a non-zero entry suppresses
    // that event's trigger root — root_fn returns a constant so CVODE stops
    // detecting its zero-crossings. Set when an event is found to be chattering
    // (the Zeno pathology a non-negativity clamp hits once its clamped variable
    // decays far below atol and floating-point noise re-trips the trigger every
    // micro-step). Left null — and thus completely inert — for models without
    // events. Owned by run().
    const char *event_dormant = nullptr;

    // Triggers held at the start of a run (issues #340, #934): per-event, or
    // null; an entry of 1 holds that event's root at "false" while
    // t < start_hold_end. See `start_hold` in run(). Owned by run().
    const char *event_start_hold = nullptr;
    double start_hold_end = -std::numeric_limits<double>::infinity();

    // Residual expression ids of this run's state-dependent rate-law switches
    // (issue #150), in root order AFTER the event and GH #72 discontinuity
    // roots. Unlike those two — booleans, rooted as `value − 0.5` — these are
    // rooted on the residual itself, so CVODE brackets the crossing on the very
    // function the saltation jump differentiates there. Null (and the root set
    // unchanged) for every model with no such condition. Owned by run().
    const std::vector<int> *state_switch_roots = nullptr;
    // The state-switch residuals as the root search last read them, and the
    // time it read them at, for the window screen in run() (NaN where held,
    // which the root search does not read as it is). Not kept where null.
    std::vector<double> *switch_g_seen = nullptr;
    double switch_g_seen_t = std::numeric_limits<double>::quiet_NaN();

    // Issue #897: per state-switch root, what to report instead of a residual
    // that evaluates to exactly 0.0, or 0.0 to report it as it is. Set when a
    // run steps on past a root the flow does not carry: a residual parked at
    // exactly zero there would otherwise read as a second root at the same
    // instant, which CVODE refuses ("Root found at and very near t"). A restart never
    // needs it, since CVODE sets a root that is zero at the restart aside
    // itself, so the root and crossing-stop restarts clear every hold. One that
    // outlives a restart elsewhere costs at most an extra root return where the
    // residual next leaves zero. Null wherever state_switch_roots is. Owned by
    // run().
    const std::vector<double> *state_switch_zero_hold = nullptr;

    // Issue #908: which state-switch residuals are held off the root search,
    // and what CVODE is shown for them (StateSwitchHold). Null wherever
    // state_switch_roots is. Owned by run(); every restart releases it.
    StateSwitchHold *state_switch_hold = nullptr;

    // Issue #1279: the residuals of the rate-law equalities a sensitivity run
    // watches, rooted after the state-switch roots as `0.5` while the residual
    // is exactly 0 and `-0.5` otherwise, so the root is the state leaving the
    // surface (or reaching it). Null, and the root set unchanged, wherever the
    // run has no such equality. Owned by run().
    const std::vector<int> *held_equality_roots = nullptr;
    // Issue #1669: what the root function reads of the model, found for the
    // expressions it evaluates (every event trigger, then the discontinuity
    // triggers, the state-switch residuals and the held equalities) and kept
    // while the two lists a run sets stay the ones it was found for.
    NetworkModel::ReadPlan root_plan;
    bool root_plan_found = false;
    const std::vector<int> *root_plan_switches = nullptr;
    std::size_t root_plan_n_switches = 0;
    const std::vector<int> *root_plan_held = nullptr;
    std::size_t root_plan_n_held = 0;
    // Per held equality, the last time and state the root function read it
    // exactly 0 at, `ns` doubles each: the state on the surface a root
    // tolerance before the root of its leaving, where CVODE's interpolant read
    // it while bracketing. Null wherever held_equality_roots is.
    std::vector<double> *held_on_t = nullptr;
    std::vector<double> *held_on_y = nullptr;

    // Earliest state at which a callback produced a non-finite value with no
    // clamp left to try (GH #336). Written by the RHS / Jacobian /
    // sensitivity-RHS callbacks, read only if the integration fails — see
    // NonFiniteWitness above.
    NonFiniteWitness nonfinite_witness;
    // The species whose value a step's equation puts below the smallest double, or -1
    // (src/newton_guard.cpp, issue #1630).
    int starved_species = -1;
    // How often the value RHS read f at a state other than the one it was given.
    long off_y_readings = 0;
    // Of those, the ones that read a species as 0 that is further below 0 than the solver's error
    // puts one: over kClampNoiseAtols absolute tolerances. Its rates are of another state.
    long far_off_y_readings = 0;

    // The time CVODE was last re-initialised at: a crossing the run stopped on,
    // a switch jump, a root, an event (issue #545). Written by
    // Impl::reinit_cvode, read only on a failure path, to tell a step that
    // collapsed where the run had just restarted — see sensitivity_restart_hint.
    double last_restart_t = std::numeric_limits<double>::quiet_NaN();

    // GH #395: hand CVODES the recoverable code when the sensitivity RHS goes
    // non-finite, instead of passing the value through. Resolved once per run
    // (not per callback, and not once per process — a function-local static
    // would make the hatch unsettable from a test that has already run one
    // solve). BNGSIM_SENS_NONFINITE_RECOVER=0 restores the pre-#395 behaviour.
    bool sens_recover_nonfinite = true;

    // GH #392: the per-species absolute tolerance the sensitivity RHS uses to
    // decide that a negative state component is numerically zero rather than
    // negative, and the clamped copy it evaluates at. Both empty on a run with
    // no sensitivities, and on one whose sensitivity RHS never goes non-finite.
    // BNGSIM_SENS_CLAMP_NUMERIC_ZERO=0 leaves the tolerance vector empty, which
    // is what turns the retry off.
    std::vector<double> sens_zero_atol;
    std::vector<double> sens_zero_scratch;

    // Issue #1298: where the value RHS's last call at (off_y_t, off_y_from)
    // read f at another state than that y (the GH #135 clamp, or the #1340
    // reading near 0 after it), that state, off_y_state. CVODES calls the
    // sensitivity RHS at the same (t, y) next, with the f it was handed, and
    // reads its columns there too. A later call at that (t, y) that reads f at
    // y itself clears it, and so does a new run. Kept only where note_off_y is
    // set: a run with the compiled sensitivity RHS, unless
    // BNGSIM_SENS_AT_VALUE_STATE=0.
    bool note_off_y = false;
    // Issue #1466: whether the closed-form Jacobian's retry keeps J's slope in
    // the slots it read at 0 (a forward-sensitivity run on the compiled
    // sensitivity RHS, which reads its columns there with the slope kept) or
    // zeroes those columns, as the flow the run integrates has none there
    // (zero_columns_read_at_zero).
    bool jac_keeps_clamped_slopes = false;
    bool off_y_valid = false;
    double off_y_t = 0.0;
    std::vector<double> off_y_from;
    std::vector<double> off_y_state;
    // The slots an assignment put below 0, for sens_may_read_at and for GH
    // #392's snap (clamp_state_numerically_zero, issue #1470): the run's
    // start, or a restart that changed the slot (mark_put_below), and not back
    // at or above 0 at an accepted step since (clear_put_below). any_put_below
    // is whether any is; put_below_tn and put_below_h are the step last read;
    // put_below_from is the state CVODE was last started from. Kept where
    // keep_put_below is set: a run with the compiled sensitivity RHS, whatever
    // BNGSIM_SENS_AT_VALUE_STATE says, since the snap reads the marks too.
    bool keep_put_below = false;
    std::vector<char> put_below;
    std::vector<double> put_below_from;
    bool any_put_below = false;
    double put_below_tn = std::numeric_limits<double>::quiet_NaN();
    double put_below_h = std::numeric_limits<double>::quiet_NaN();
    // Issue #2018: the run's stop roots, after the model's own n_model_roots
    // roots in CVODE's root vector (cvode_run_root_fn), and the stack their
    // programs are evaluated on. Null where the run has none.
    const std::vector<StopRoot> *stop_roots = nullptr;
    std::vector<double> *stop_stack = nullptr;
    int n_model_roots = 0;
    // Issue #1339: the watch on the model's pole guards, which
    // cvode_run_ewt reads. Null where the run has none.
    PoleGuardWatch *pole_watch = nullptr;
    // Set on a sensitivity run whose tolerances follow the state (issue #2484).
    LiveSensTolerances *live_sens = nullptr;
    // Issue #2055: one-sided surface limit at a held restart (PR #2302),
    // and compiled rooted surfaces for cvode_held_root_fn. Both null outside
    // a rooted held run.
    const HeldRestartLimit *held_restart_limit = nullptr;
    const HeldRootRuntime *held_roots = nullptr;
    // What cvode_held_root_fn gives in place of its functions, while CVODES is taken past a root it
    // stopped at (CvodesIntegrator::pass_the_root). Null everywhere else.
    const std::vector<double> *held_roots_as = nullptr;
    // Issue #2057: the surfaces a held run slides along. Null outside a plain rooted held run.
    HeldSlides *held_slides = nullptr;
    // The Jacobian CVODES was given (setup_linsol_and_jac): null for none, and where it is a
    // difference quotient of the right-hand side CVODES was given.
    CVLsJacFn jac_fn = nullptr;
    // Issue #1836: the time of the run at a time of CVODES', which each callback is called with.
    // The two are one in every run of the previous engine.
    SolverClock clock;
};

// A right-hand side as cvode_rhs and cvode_codegen_rhs read it on the branches the model holds:
// the one a run on `data` integrates (issue #2057).
using RhsBody = int (*)(sunrealtype, N_Vector, N_Vector, void *);
RhsBody rhs_body_of(const CvodeUserData &data);

// One-sided limit of f at a restart sitting exactly on a surface (PR #2302,
// issue #2055: e.g. atan(1/X) at X = 0 on X < 0). Returned only when CVODE
// evaluates f at (t, x) to the bit, leaving x unmoved (contract G3).
struct HeldRestartLimit {
    bool active = false;
    double t = 0.0;
    std::vector<double> x;
    std::vector<double> f;

    bool matches(double t_eval, const double *y_ptr, int n) const {
        if (!active || t_eval != t || static_cast<int>(x.size()) != n)
            return false;
        for (int i = 0; i < n; ++i)
            if (y_ptr[i] != x[static_cast<std::size_t>(i)])
                return false;
        return true;
    }

    // Issue #2377: the columns' right-hand side to start from at a restart
    // where, on the surface, it is not finite (Integrator::set_columns_start).
    // `cols_refusal` is kept, and `cols_steps` counts the steps taken, until
    // the run leaves that start; both integrator-side. Issue #2407: a start
    // just past such a surface keeps the refusal and counts the steps with
    // no right-hand side of its own (Integrator::watch_columns_start), and
    // `cols_species`, where not empty, names the species whose leaving the
    // start counts: those of the surface the run crossed there.
    bool cols_active = false;
    double cols_t = 0.0;
    double cols_u = 0.0; // cols_t on the solver's clock (SolverClock)
    std::vector<double> cols_x;
    std::vector<double> cols_s;
    std::vector<double> cols_fs;
    std::exception_ptr cols_refusal;
    long cols_steps = 0;
    std::vector<int> cols_species;
    // Issue #2059: with a window, the entries `cols_on` marks go from
    // `cols_fs` at cols_u to `cols_end` at its end, whatever the state and the
    // columns are (Integrator::set_columns_opening). The window can be shorter
    // than the doubles of the run are apart, so it is told on the solver's clock.
    double cols_window = 0.0;
    std::vector<char> cols_on;
    std::vector<double> cols_end;
    std::vector<double> cols_x_end;
    std::vector<double> cols_s_end;
    std::vector<double> cols_s_start;
    std::vector<double> cols_powers;
    double cols_past = 0.0;
    double cols_off = 0.0; // how long the first step from there is to be; 0: as CVODES picks it

    // Writes those entries of column `iS` at `u`, inside the window.
    void open_column(double u, int n, int iS, double *ySdot) const {
        if (!(cols_window > 0.0) || iS < 0 || u < cols_u || u >= cols_u + cols_window)
            return;
        const auto un = static_cast<std::size_t>(n);
        const std::size_t off = static_cast<std::size_t>(iS) * un;
        if (off + un > cols_on.size())
            return;
        const double part = (u - cols_u) / cols_window;
        for (std::size_t i = 0; i < un; ++i)
            if (cols_on[off + i])
                ySdot[i] = cols_fs[off + i] + part * (cols_end[off + i] - cols_fs[off + i]);
    }

    // Inside the window the line has another part of its integral behind it than the power
    // it stands for, and the two are one at its end alone. Moves column `iS`, as CVODES has
    // it at `u`, by the difference, for a row, an event or a run's end there.
    void read_column(double u, int n, int iS, double *yS) const {
        const double q = u - cols_u;
        if (!(cols_window > 0.0) || !(q > 0.0) || !(q < cols_window))
            return;
        const auto un = static_cast<std::size_t>(n);
        const std::size_t off = static_cast<std::size_t>(iS) * un;
        for (std::size_t i = 0; i < un && off + un <= cols_on.size(); ++i)
            if (cols_on[off + i])
                yS[i] += off_the_line(off + i, q);
    }

    // The power a·((q + past)^p - past^p) + b·q that moves entry `k` over the window as the
    // columns do, and ends at their rate there, less the line, a time `q` into it.
    double off_the_line(std::size_t k, double q) const {
        const double w = cols_window;
        const double p = cols_powers[k];
        const double at_past = std::pow(cols_past, p);
        const double rate = p * std::pow(w + cols_past, p - 1.0);
        const double bend = std::pow(w + cols_past, p) - at_past - rate * w;
        if (!(p < 1.0) || !(bend > 0.0))
            return 0.0;
        const double a = (cols_s_end[k] - cols_s_start[k] - cols_end[k] * w) / bend;
        const double b = cols_end[k] - a * rate;
        const double line = q * (cols_fs[k] + 0.5 * (q / w) * (cols_end[k] - cols_fs[k]));
        return a * (std::pow(q + cols_past, p) - at_past) + b * q - line;
    }

    // Column `iS`'s start where CVODES evaluates it at (cols_t, cols_x) with
    // that column as cols_s has it, to the bit; null anywhere else.
    const double *column_at(double t_eval, const double *y_ptr, int n, int iS,
                            const double *ys_ptr) const {
        if (!cols_active || t_eval != cols_t || static_cast<int>(cols_x.size()) != n || iS < 0)
            return nullptr;
        const auto off = static_cast<std::size_t>(iS) * static_cast<std::size_t>(n);
        if (off + static_cast<std::size_t>(n) > cols_s.size())
            return nullptr;
        for (int i = 0; i < n; ++i) {
            const auto u = static_cast<std::size_t>(i);
            if (y_ptr[i] != cols_x[u] || ys_ptr[i] != cols_s[off + u])
                return nullptr;
        }
        return cols_fs.data() + off;
    }
};

// Format a double the way a diagnostic wants it: enough digits to see that a
// concentration is -1.2e-09 rather than "0", without printf's 6-digit padding.
// A NaN is "nan" whatever its sign bit, which means nothing: glibc prints the one
// x86 answers for log(-1) as "-nan", and macOS prints "nan".
inline std::string diag_number(double v) {
    if (std::isnan(v))
        return "nan";
    std::ostringstream os;
    os << std::setprecision(6) << v;
    return os.str();
}

// Run a CVODE callback body without letting an exception escape into SUNDIALS
// (issue #589). SUNDIALS is C, so unwinding through its frames is undefined
// behaviour and leaves the integrator's memory mid-step. The first exception is
// parked on the user data and the callback returns -1, CVODE's unrecoverable
// failure code; rethrow_pending_callback_error raises it once CVode() returns.
template <class Body> static int guard_cvode_callback(void *user_data, Body &&body) noexcept {
    try {
        return body();
    } catch (...) {
        auto *data = static_cast<CvodeUserData *>(user_data);
        if (data != nullptr && !data->callback_error) {
            data->callback_error = std::current_exception();
        }
        return -1;
    }
}

// ─── Forward-sensitivity run state ───────────────────────────────────────────
//
// Everything Impl::setup_forward_sensitivities() resolves for one run(): the
// column counts, the CVODES sensitivity vectors, and the contiguous arrays
// CVODES and the codegen sensitivity RHS read through raw pointers stored in
// CvodeUserData. Held by value in run() so those pointers stay valid for the
// whole integration (the sizes are fixed once setup returns).
// Issue #545: which parameter columns integrate V = S + c·f instead of S (see
// codegen_abi.hpp), and what converting them back needs. A column enters its frame
// at a crossing whose ∂t*/∂p matches one of its parameter's emitted cases, and
// leaves it at the next restart of any kind; outputs, the error floor's term scale
// and the carry-over seed read S from V in between.
struct ComovingFrames {
    bool enabled = false; // the .so has the cases and the run has no event
    // The .so has the cases and the run has an event, so every column is plain
    // (issue #958). A column that would have entered a frame for a power that
    // is singular at the run's values is refused where it would have entered.
    bool off_for_events = false;
    // The counter clock species, where a rate law has a power of a counter
    // that is singular at the run's values (issue #948). A column that moves
    // one of them is refused.
    std::vector<int> counters_under_a_power;
    // The parameter values bngsim_codegen_edge_without_case is asked at (issue
    // #1003), whether or not the .so has a case: null with no codegen .so.
    const double *edge_param_values = nullptr;
    std::vector<int> plist;      // per column: the case the comoving RHS reads, or -1
    std::vector<double> c;       // per column: the shift the column was entered with
    std::vector<char> clock_row; // per species: a unit-rate clock, whose row stays S
    // f at the last entry, twice. `f_entry_after` is the nudged f⁺ the jump used, so
    // a second crossing at the same instant leaves V for exactly the S⁺ the first
    // jump made. `f_entry_instant` is f with the clock exactly on the crossing, which
    // is what S at that instant is read with: see apply_switch_sensitivity_jump.
    std::vector<double> f_entry_after;
    std::vector<double> f_entry_instant;
    double t_entry = std::numeric_limits<double>::quiet_NaN();
    const double *param_values = nullptr; // what the emitted case table evaluates c from
    int n_active = 0;
    // The run's switch times, in order: what "the crossing still to come" is.
    const std::vector<const SwitchTimeSens *> *switches = nullptr;
    // The restart that begins the stretch the run is on. The run looks there at
    // what the comoving columns need on it: a stop short of the next crossing
    // to leave a frame at, or to enter one ahead of a switch time.
    double entry_request = std::numeric_limits<double>::quiet_NaN();
};

struct SensitivityState {
    int n_p = 0;                         // requested parameter columns
    int n_ic = 0;                        // requested initial-condition columns
    int n_total = 0;                     // n_p + n_ic
    NVectorArrayGuard yS;                // CVODES sensitivity vectors (param cols first)
    std::vector<int> param_indices;      // 0-based parameter indices
    std::vector<int> ic_species_indices; // 0-based species indices for IC sens
    std::vector<double> pbar;            // parameter scaling factors for CVODES
    std::vector<double> p;               // contiguous parameter values (CVODES reads this)
    std::vector<double> p_nominal;       // p before any probe (issue #690)
    std::vector<int> plist;              // which indices in p to perturb
    std::vector<char> pin_mask;          // switch-time params held nominal (issue #48)
    std::vector<double> pin_nominal;     // their nominal values
    // Hoisted so the event-fire sensitivity jump (GH #212) can re-init the
    // sensitivity vectors with the same method CVodeSensInit1 was given.
    int method = CV_STAGGERED;

    // ── Sensitivity error floor (issue #177) ─────────────────────────────
    // The per-(state × column) absolute tolerance handed to
    // CVodeSensSVtolerances, kept alive past setup so it can be refreshed
    // mid-run, plus the base tolerance it is a max() against.
    NVectorArrayGuard abstolS;
    std::vector<double> atolS_base; // n_sens*ns, column-major by column
    LiveSensTolerances live;        // what follows the state, over abstolS (issue #2484)
    // The absolute tolerance row i of column iS is held to where y_i is `x`.
    double atol_at(int iS, std::size_t i, double x) const {
        const double floor = N_VGetArrayPointer(abstolS[iS])[i];
        const double of_x =
            live.share.empty() ? 0.0 : live.share[static_cast<std::size_t>(iS)] * std::abs(x);
        return of_x > floor && std::isfinite(of_x) ? of_x : floor;
    }
    // Per (row, column): the largest |s_i| at which row i was found unresolvable
    // against its column's own noise (issue #183). A high-water mark, so the
    // relaxation is never withdrawn — see refresh_sens_error_floor.
    std::vector<double> floor_unresolvable; // n_sens*ns
    std::vector<double> floor_terms;        // ns scratch: Σ|term| of one column's row
    std::vector<double> floor_jac;          // nnz scratch: the analytical Jacobian
    std::vector<double> floor_row_tau;      // ns scratch: how long a row keeps its roundoff (#2484)
    std::vector<double> floor_reach;        // ns scratch: one column's roundoff, row by row (#2484)
    double floor_tau = 0.0;                 // time scale ε·Σ|term| is multiplied by
    double floor_rtol = 0.0;                // reltolS, needed to re-tell CVODES
    bool floor_active = false;
    // Which noise sources this run floors. Requested through
    // BNGSIM_SENS_FLOOR_PARTS, then narrowed by what the model can actually
    // supply — an emitted term scale, an analytical Jacobian, or neither.
    bool floor_do_dfdp_terms = true;     // Σ|term| of ∂f/∂p, from the emitter
    bool floor_do_jac_terms = true;      // Σ_j|J_ij||s_j|, from the analytical Jacobian
    bool floor_do_col_norm = true;       // ε‖s‖∞, the column's representation floor
    bool floor_do_unresolvable = true;   // relax rows whose rtol band is under ε‖s‖∞ (#183)
    double floor_unresolvable_cap = 1e3; // ulps of ‖s‖∞ the relaxation may reach
    int floor_refreshes = 0;
    double floor_max_relax = 1.0; // largest floor/base ratio applied, for diagnostics

    ComovingFrames comoving; // issue #545
};

// What `land_clock_on_threshold` needs in order to ask whether moving the clock
// would step over a registered root. `n_roots == 0` — a .net model with no rate
// law switched on its state (issue #897), which is most of what issue #443 is
// about — skips the question and leaves the other fields unused.
struct RootSignWatch {
    int n_roots = 0;
    void *user_data = nullptr;
    std::vector<sunrealtype> *before = nullptr; // scratch, n_roots entries
    std::vector<sunrealtype> *after = nullptr;  // scratch, n_roots entries
};

// Issue #936 — the concentration rescale a compartment resize injects (GH #74),
// marked by the loader with the compartment's size and its base. It is stored
// as base·(size before)/(size after the event's other assignments), not from
// its expression: the amount is the one the species has when the resize
// executes, and the new size the one the compartment takes.
inline bool is_resize_rescale(const Event &ev, std::size_t a) {
    return a < ev.assignment_rescale_size_expr.size() && ev.assignment_rescale_size_expr[a] >= 0;
}

// The clock crossings that share an event batch's instant (issue #767): the
// issue #48 records there, switch times a requested column moves. `pending`
// have their jump still to come, after the event's. `applied` took theirs at a
// stop on this instant already: a trigger written `time > tau` rises a few ulp
// after the stop at tau.
struct ClockCrossingsAtEvent {
    std::vector<const SwitchTimeSens *> pending;
    std::vector<const SwitchTimeSens *> applied;
    // The fixed crossings on or beside this instant: thresholds on the time or
    // on a counter that no column moves, so they have no record. The event's
    // own trigger time is one of them when it is a fixed threshold itself.
    std::vector<CrossingStop> fixed_stops;
    // Every record within the reach of those, on the instant or not. Its jump is
    // its own, taken at its own stop, and would be read as a fixed switch's: a
    // fixed crossing within one instant of a record on the same clock is left
    // to the record, which the detector has told of the fixed crossings it
    // found there. One it did not find, a `floor` step on a fitted switch, is
    // not seen (issue #944).
    std::vector<const SwitchTimeSens *> within_reach;
};

// One immediate fire of a same-instant event batch, in the order the batch
// executed (issue #722). The sensitivity jump composes the batch from these.
struct ExecutedEventFire {
    int event_idx = -1;
    // Its assignment values were frozen at the trigger time (SBML
    // useValuesFromTriggerTime), so they read the pre-batch state. Otherwise
    // they read the state the earlier fires of the batch left, as a resize's
    // rescale always does (rescale_reads_execution_state).
    bool from_trigger_time = true;
    std::vector<double> values; // what each assignment wrote, in declaration order
};

// Each constant from here to kComovingStateSwitchRelTol has a row in
// docs/development/tolerance-table.md.

// How many ulp either side of a switch time the clock is nudged to read the
// two branches there, and so how close two times have to be for the run to
// treat them as one instant (issue #737). The Python detector groups crossings
// by the same reach (`_switch_sensitivity._same_instant`).
inline constexpr double kSwitchInstantUlps = 64.0;

// Issue #947: how many times the step back that tells a crossing from a jump
// is doubled, past where a residual moves by less than its own rounding.
inline constexpr int kHeldProbeDoublings = 20;

// What `Impl::changes_inside` and `Impl::settled_next_step` work in: CVODE's
// history at tn, its error weights and error estimates, and the predicted
// state, the predicted rate and the rate at a place.
struct LookScratch {
    // The derivatives of CVODE's history polynomial at tn, 0 to its order.
    std::vector<NVectorGuard> dky;
    NVectorGuard weights, errors;
    std::vector<double> y_at, f_pred, f_at;
    // I - dt*J from CVODE's last Jacobian, and a solver of the look's own for
    // it (CVODE's holds its factors for its own step), with the change in rate
    // and what the corrector makes of it.
    SUNMatrixGuard step_matrix;
    SUNLinSolGuard step_solver;
    NVectorGuard moved, corrected;
    // The look the run last asked for, and what it found (issue #1958): see
    // changes_inside.
    struct Asked {
        bool valid = false;
        double tn = 0.0, end = 0.0;
        int order = 0;
        bool reads_rate = false;
        std::vector<int> residuals;
        std::vector<char> held;
        // dky[0] to dky[order], then the error weights.
        std::vector<double> history;
        double found = 0.0;
        bool end_fails = false;
    } asked;
};

// The least time scale a plain run's instants are measured on (see
// `reached_stop` in CvodeSimulator::run; `_PLAIN_INSTANT_FLOOR` in
// _switch_sensitivity.py is the same number).
inline constexpr double kPlainInstantFloor = 1e-125;

// How near an output point counts as reached, from the time a run stands at:
// CVODE's own measure of a distance it will not integrate over ("tout too close
// to t0": less than 2 ulp-scale of the time), and nothing narrower than the
// least distance two instants of a plain run are told apart by. Both output
// loops read it: CvodeSimulator::run's (see `reached_output` there) and
// Impl::run_warm's before its first step (issue #1501).
inline double near_output(sunrealtype t, double out) {
    return std::max(2.0 * std::numeric_limits<double>::epsilon() *
                        std::max(std::fabs(static_cast<double>(t)), std::fabs(out)),
                    kSwitchInstantUlps * std::numeric_limits<double>::epsilon() *
                        kPlainInstantFloor);
}

// How far short of the next crossing, as a part of the stretch from the last
// restart to it, the run stops for its comoving columns (issue #760): a frame
// entered at a crossing is left there, and a column that enters ahead of its
// own crossing does so there.
inline constexpr double kComovingEntryFraction = 1.0 / 16.0;

// The bits of bngsim_codegen_comoving_approach (see codegen_abi.hpp).
inline constexpr int kComovingApproached = 1;

inline constexpr int kComovingIdle = 2;

inline constexpr int kComovingPlainFails = 4; // issue #958

// How long a frame entered at a crossing has to have run before the next restart,
// and how long the stretch a column enters ahead on has to be, in ulp of the
// time. A restart closer than this to a window edge that opens or closes as a
// power leaves a column plain where its forcing is unbounded: 1e-4 to 1e-2
// off, measured out to 500 of the root finder's read-backs at t = 3 and 5,000
// at t = 1e6. This is 8,192 of them, and inside it the run is refused.
inline constexpr double kComovingMinStretch = 8192.0 * 400.0;

// Two times that are one instant to that nudge.
inline bool one_switch_instant(double a, double b) {
    return std::fabs(a - b) <= kSwitchInstantUlps * std::numeric_limits<double>::epsilon() *
                                   std::max({std::fabs(a), std::fabs(b), 1.0});
}

// An event and a rate-law switch on one instant commute when the event's
// Jacobian carries the switch's jump at the pre-event state onto its jump at the
// post-event state (issue #767). The two are compared row by row, to what they
// can be read to: this fraction of the jumps themselves, and this many ulp of
// the flows they were differenced from.
inline constexpr double kEventJumpRelTol = 1e-8;

inline constexpr double kEventJumpUlps = 1e3;

// The derivative of an event's assigned value is a difference over a millionth
// of the state or parameter. Where that keeps fewer digits than this, the
// difference is taken again over a wider step (see apply_event_sensitivity_jump).
inline constexpr double kAssignedDerivativeRelTol = 1e-9;

// That difference is no derivative where the value steps, bends or turns inside
// it, and the run is refused there (issue #915). A value is taken as smooth
// across the step where what a smooth value leaves out of its half-step
// differences is under this fraction of what the value moves by across it.
inline constexpr double kAssignedSmoothRelTol = 1e-3;

// The slope a value may have across the difference step and still be taken for
// flat at the point: per unit relative change of what is moved, against the
// value's scale.
inline constexpr double kAssignedFlatSlope = 1e-6;

// The difference is taken over this fraction of what is moved, each way.
inline constexpr double kAssignedDifferenceStep = 1e-6;

// How long a trigger that starts on its threshold is held (see start_hold):
// kStartHoldUlps·eps·|t_start| (1e4 to 2e4 doubles of t_start), past where
// the rounding of the elapsed time decides a sign.
inline constexpr double kStartHoldUlps = 1.0e4;

// Event D6 guards shared by live and held runs (docs/development/tolerance-table.md).
inline constexpr int CHATTER_LIMIT = 50;

inline constexpr double REARM_TOL_FACTOR = 1024.0;

inline constexpr int CASCADE_LIMIT = 100000;

// Scratch for the issue #48 switch-time sensitivity jump: the RHS on either
// branch at the crossing state, and the state copy whose clock gets nudged
// across the threshold to select the branch. Owned by run() and sized once,
// before the integration loop, so a crossing itself allocates nothing.
struct SwitchJumpScratch {
    std::vector<double> f_minus;
    std::vector<double> f_plus;
    std::vector<double> ywork;
    // f with THIS crossing's condition alone on its before-branch, for a
    // crossing that shares its instant with another (issue #375). Sized with
    // the rest; untouched on the overwhelmingly common isolated crossing.
    std::vector<double> f_iso;
    // Set by apply_switch_sensitivity_jump where the crossing it was given does
    // not commute with the one it is delayed past, and its jump was taken from
    // the side that was read (issue #1822). Cleared by the caller.
    bool one_sided = false;
    // The species whose reading at a hair, half of it and a quarter is not a
    // jump, for a crossing read from one side of a kink; -1 where it is one.
    // Cleared by the caller with one_sided.
    int not_a_jump_species = -1;

    void resize(int ns) {
        f_minus.resize(static_cast<size_t>(ns));
        f_plus.resize(static_cast<size_t>(ns));
        ywork.resize(static_cast<size_t>(ns));
        f_iso.resize(static_cast<size_t>(ns));
    }

    // Non-copyable on purpose: taking this by value would compile and run,
    // and the only symptom would be the per-crossing allocation the pre-sizing
    // exists to avoid. SensitivityState gets this for free (its N_Vector guard
    // is non-copyable); this one has to ask.
    SwitchJumpScratch() = default;
    SwitchJumpScratch(const SwitchJumpScratch &) = delete;
    SwitchJumpScratch &operator=(const SwitchJumpScratch &) = delete;
};

struct ObsSensTerm;

// Defined, and described, in src/cvode_simulator.cpp. Hidden, so that a compiler
// that builds for a shared library may still inline them there.
#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif
double scale_a_restart_overreaches(void *cvode_mem, NetworkModel &model, N_Vector y, double tout,
                                   double rtol, double atol, const std::vector<double> &atol_v,
                                   const SolverClock &clock = {});
void refuse_a_restart_too_far(void *cvode_mem, NetworkModel &model, N_Vector y, double tout,
                              double rtol, double atol, const std::vector<double> &atol_v,
                              const SolverClock &clock = {});
void refuse_a_clock_past_the_doubles(void *cvode_mem);
[[noreturn]] void refuse_a_stall(void *cvode_mem, const char *context, const std::string &what,
                                 CvodeUserData &data);
bool only_creeps(double each, double at, double left);
constexpr long kCreepingSteps = 100000;
void retry_while_advancing(void *cvode_mem, sunrealtype t_target, N_Vector y, sunrealtype *t_ret,
                           int &flag, const char *context, CvodeUserData &data,
                           const std::function<void()> &check_budget,
                           const std::function<bool(double)> &handled = nullptr,
                           long window_steps = 0, long steps_at_first = 0);
void pole_plan_build(PolePlan &p, const NetworkModel &model);
int cvode_tracking_ewt(N_Vector y, N_Vector ewt, void *user_data);
void pole_watch_install(PoleGuardWatch &w, const PolePlan &plan, CvodeUserData &data,
                        void *cvode_mem, N_Vector y, double rtol, double atol,
                        const std::vector<double> &atol_v);
// What a refusal says after the laws that are not finite, where every species is.
inline std::string outside_its_domain() {
    return " bngsim evaluates a rate law literally, so a state outside its domain — a logarithm, a "
           "sqrt or a fractional power of a negative value — stays nan, and the corrector cannot "
           "converge through one. Constrain the species, or write the law so it is defined there.";
}
std::string describe_nonfinite_laws(NetworkModel &model, double t, const double *y, int &n_laws);
void rethrow_pending_callback_error(CvodeUserData &data);
std::string cvode_failure_flag(int flag, const CvodeUserData &data);
std::string cvode_failure_message(double t, int flag, CvodeUserData &data,
                                  double t_internal = std::numeric_limits<double>::quiet_NaN());
void refuse_an_output_inside_the_roundoff(NetworkModel &model, sunrealtype t, N_Vector y,
                                          double out, double rtol, double atol,
                                          const std::vector<double> &atol_v);
bool moves_inside_the_roundoff(NetworkModel &model, double t, N_Vector y, double out, double rtol,
                               double atol, const std::vector<double> &atol_v);
double stop_root_value(const StopRoot &root, double t, const double *x, const NetworkModel &model,
                       std::vector<double> &stack);
void validate_stop_roots(const SolverOptions &opts, int n_state, int n_obs);
std::vector<std::pair<int, int>> build_assignment_rule_copyback(const NetworkModel &model);
std::vector<ObsSensTerm> build_observable_sens_terms(const NetworkModel &model);
std::vector<double> sens_floor_ladder(const SensitivityState &sens, double t_start,
                                      const std::vector<double> &t_out);
#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

// Puts the model at (t, x): the species' concentrations, the observables, the functions, and the
// rateOf buffer a trigger may read (GH #106).
void sync_model(NetworkModel &model, double t, const double *x, int ns);
// For the held engine, between two calls of CVODE: `f`, the right-hand side at (t, x), read
// again where it is not finite as the callbacks read it there, with what the solver's error
// left a little below 0 taken as 0. True where that made it finite; `f` is as it was
// otherwise.
bool reread_below_zero(CvodeUserData &data, double t, const double *x, double *f);
// The right-hand side at (t, x), read so.
void derivs_as_stepped(CvodeUserData &data, double t, const double *x, double *f);
// The same with, in `f_scale`, the gross flux behind each: the terms' sum by size.
void flux_split_as_stepped(CvodeUserData &data, double t, const double *x, double *f,
                           double *f_scale);

// ─── CvodeSimulator::Impl ───────────────────────────────────────────────────

struct CvodeSimulator::Impl {
    NetworkModel &model;
    // The plan of the model's guards the pole watch reads (issue #1339), built
    // at the first run that has guards and kept until they change: the version
    // of them it is the plan of (NetworkModel::pole_guards_version). Built at
    // each run, a glycolysis model's took 0.3 ms of a 0.45 ms run.
    PolePlan pole_plan;
    std::uint64_t pole_plan_version = 0;
    const PolePlan &pole_plan_now() {
        if (pole_plan_version != model.pole_guards_version()) {
            pole_plan_version = 0;
            pole_plan_build(pole_plan, model);
            pole_plan_version = model.pole_guards_version();
        }
        return pole_plan;
    }
    double rtol = 1e-8;
    double atol = 1e-8;
    // Simulator-level per-species absolute tolerance (issue #196). Empty keeps
    // the scalar `atol` above. A non-empty SolverOptions::atol_vec on the run
    // itself wins over this, mirroring how opts.atol wins over `atol`.
    std::vector<double> atol_vec;
    int max_steps = 20000; // Matches SolverOptions::max_steps default

    // Direct linear solver chosen by the most recent setup_linsol_and_jac()
    // (a LinearSolverKind). Both run() and run_warm() call setup just before
    // integrating, so this is fresh when the solver stats are recorded.
    int linear_solver_used = LINEAR_SOLVER_DENSE;
    // The ordering the run's KLU solver was made with, as SUNDIALS' code; -1
    // where the solver is not KLU (issue #2306). Set where linear_solver_used is.
    int klu_ordering_used = -1;

    // ─── Counters of the run's closed segments (issue #182) ─────────────────
    // Every CVodeGetNum* counter restarts at 0 on a (re-)initialization, and
    // this path re-initializes at every event fire, switch crossing and chatter
    // re-arm. Sampling them once at the end therefore reports only the segment
    // after the LAST re-init — which is empty, and so reads 0 steps, when an
    // event fires at the final instant (the issue's `t_ins == t_end`). What a
    // caller wants is the run, so the segments are banked here as they close:
    // reinit_cvode() adds the segment CVodeReInit is about to zero, and
    // record_solver_stats() adds the one still open. Reset at the top of each
    // run (both paths), since the counts belong to that run alone.
    struct SegmentCounters {
        long int steps = 0;
        long int rhs_evals = 0;
        long int lin_solv_setups = 0;
        long int nonlin_iters = 0;
        long int nonlin_conv_fails = 0;
        long int err_test_fails = 0;
        // The sensitivity solve's own counters (issue #384). Banked across
        // re-inits alongside the state's, for the same reason (#182).
        long int sens_conv_fails = 0;
        long int sens_err_test_fails = 0;
        // CVODE's own difference-quotient Jacobian's f calls, where it forms
        // one (CVodeGetNumLinRhsEvals; issue #1333). Every run gives it a
        // callback of bngsim's, so this is 0 today; it is read so that a path
        // that one day leaves CVODE to its own quotient is counted too.
        long int lin_rhs_evals = 0;
        // The Jacobians CVODE asked for (CVodeGetNumJacEvals), where
        // n_jac_evals counts the linear-solver setups, which can reuse one
        // (issue #1333).
        long int jac_formations = 0;
        // The steps CVODE took where t + h == t (issue #1837): each moved the
        // state by h and the clock not at all. CVODES' own count, which it
        // warns of on standard error ten times and then not again.
        long int roundoff_steps = 0;

        void operator+=(const SegmentCounters &o) {
            steps += o.steps;
            rhs_evals += o.rhs_evals;
            lin_solv_setups += o.lin_solv_setups;
            nonlin_iters += o.nonlin_iters;
            nonlin_conv_fails += o.nonlin_conv_fails;
            err_test_fails += o.err_test_fails;
            sens_conv_fails += o.sens_conv_fails;
            sens_err_test_fails += o.sens_err_test_fails;
            lin_rhs_evals += o.lin_rhs_evals;
            jac_formations += o.jac_formations;
            roundoff_steps += o.roundoff_steps;
        }
    };
    SegmentCounters closed_segments;
    // The clocks of a chain of held runs, each going on where the last ended
    // (`start="live"`): the time the last one ended and the state it left, the
    // steps taken since the chain began, and the rates each trigger's clocks
    // had at its last crossing. A counter clock stands off the crossing
    // schedule by the rounding of every one of those steps (issue #2383).
    struct HeldClocksCarried {
        double t = -std::numeric_limits<double>::infinity();
        long int steps = 0;
        std::vector<std::vector<double>> rate_at_crossing;
        std::vector<double> state;
        // Of its guard on events that turn their own triggers false (held_repeat_guard.hpp).
        std::vector<std::pair<int, double>> largest;
        std::vector<std::pair<double, std::vector<std::pair<int, double>>>> off;
    } held_clocks_carried;
    // bngsim's own Jacobian quotients' f calls this run (CvodeUserData::
    // jac_rhs_evals points here), reset with closed_segments (issue #1333).
    long jac_rhs_evals = 0;

    // Whether CVODES forward sensitivity analysis is switched on for the CVODE
    // memory these counters are read from (issue #447). Set when CVodeSensInit1
    // succeeds, and cleared at the top of a run alongside `closed_segments`,
    // for the same reason: it describes this run alone.
    bool sens_active = false;

    // Issue #1837: the first row of this run recorded after a step where
    // t + h == t, -1 while there is none, and so the first row that can be
    // wrong for it; and the spacing of the doubles on the integrator's clock
    // between that row and the one before, the larger at either end, which
    // such a step is under half of. Reset with `closed_segments`.
    int roundoff_first_row = -1;
    double roundoff_spacing = 0.0;
    double roundoff_prev_clock = 0.0;
    // Note row *row*, about to be recorded at *row_time* on the integrator's
    // clock, as the first past such a step if the run has taken one by now.
    void note_roundoff_row(void *cvode_mem, int row, double row_time) {
        if (roundoff_first_row < 0 &&
            closed_segments.roundoff_steps + cvodes_roundoff_steps(cvode_mem) > 0) {
            const auto spacing = [](double t) {
                const double a = std::fabs(t);
                return std::nextafter(a, std::numeric_limits<double>::infinity()) - a;
            };
            roundoff_first_row = row;
            roundoff_spacing = std::max(spacing(roundoff_prev_clock), spacing(row_time));
        }
        roundoff_prev_clock = row_time;
    }
    void reset_roundoff_rows(double t_start) {
        roundoff_first_row = -1;
        roundoff_spacing = 0.0;
        roundoff_prev_clock = t_start;
    }
    // What the last run's steps where t + h == t were, for a run that raises,
    // whose Result Python never sees. Set as its CVODE memory is let go.
    long last_run_roundoff_steps = 0;
    int last_run_roundoff_first_row = -1;
    double last_run_roundoff_spacing = 0.0;
    void keep_roundoff_steps(void *cvode_mem) {
        last_run_roundoff_steps = closed_segments.roundoff_steps + cvodes_roundoff_steps(cvode_mem);
        last_run_roundoff_first_row = roundoff_first_row;
        last_run_roundoff_spacing = roundoff_spacing;
    }

    // The counters CVODE has accumulated since its last (re-)initialization.
    SegmentCounters read_segment_counters(void *cvode_mem) const;

    // The one way to re-initialize CVODE mid-run: banks the closing segment's
    // counters before CVodeReInit zeroes them (issue #182), then re-inits.
    // Returns CVodeReInit's flag so each caller keeps its own error message.
    int reinit_cvode(void *cvode_mem, sunrealtype t, N_Vector y) {
        return reinit_cvode(cvode_mem, t, y, t, static_cast<double>(t));
    }
    // The same where CVODE stands at `u` and goes on from `from`, both times of its own, and the
    // run's time there is `t` (SolverClock).
    int reinit_cvode(void *cvode_mem, sunrealtype u, N_Vector y, sunrealtype from, double t);

    // Cached codegen library + resolved symbols (GH #77). dlopen + dlsym +
    // dlclose on every run() is the dominant fixed per-run overhead on the
    // codegen path — enough that codegen lost to ExprTk on short-horizon
    // models where there is no integration compute to amortize it against.
    // The library is loaded once and the handle/function pointers cached,
    // keyed by .so path; repeated run()s on the same simulator reuse the
    // already-mapped library instead of re-mapping it. A path change (rare:
    // a regenerated .so) triggers a one-time reload. The DynamicLibrary stays
    // open for the simulator's lifetime and is unloaded by ~Impl.
    std::string codegen_so_path_cached;
    DynamicLibrary codegen_lib;
    CvodeUserData::CodegenRhsFn codegen_fn = nullptr;
    CvodeUserData::CodegenSensRhsFn codegen_sens_fn = nullptr;
    CvodeUserData::CodegenSensTermScaleFn codegen_sens_term_scale_fn = nullptr;
    // Issue #545: the comoving columns (see codegen_abi.hpp).
    CvodeUserData::CodegenSensRhsFn codegen_sens_comoving_fn = nullptr;
    CvodeUserData::CodegenSensTermScaleFn codegen_sens_term_scale_comoving_fn = nullptr;
    CodegenComovingCaseFn codegen_comoving_case_fn = nullptr;
    CodegenComovingClockFn codegen_comoving_clock_fn = nullptr;
    CodegenComovingApproachFn codegen_comoving_approach_fn = nullptr; // issue #760
    CodegenCounterPowerFn codegen_counter_power_fn = nullptr;         // issue #948
    CodegenEdgeWithoutCaseFn codegen_edge_without_case_fn = nullptr;  // issue #1003
    CodegenSlotPowerFn codegen_slot_power_fn = nullptr;               // issue #2054
    CvodeUserData::CodegenJacFn codegen_jac_fn = nullptr;
    CvodeUserData::CodegenJacSparseFn codegen_jac_sparse_fn = nullptr;
    CvodeUserData::CodegenOutputsFn codegen_outputs_fn = nullptr;
    CvodeUserData::CodegenOutputSensFn codegen_output_sens_fn = nullptr;

    // In-process MIR micro-JIT of the codegen RHS (GH #78). The analogue of the
    // dlopen path above: when SolverOptions::codegen_c_source is set, the C
    // source is JIT-compiled once and the resolved function pointers cached,
    // keyed by the source string. A source change forces a one-time rebuild.
    // The module comes from the process-wide MirJitCache (issue #2190), so every
    // simulator of one source shares one compile; holding it keeps the JIT'd code
    // alive for the simulator's lifetime (mirrors how codegen_lib owns the
    // dlopen'd library).
    std::string codegen_c_source_cached;
    std::shared_ptr<const MirJit> codegen_jit;

    // ─── Warm CVODE state (GH #102 reaction kernel) ─────────────────────────
    // A plain CvodeSimulator::run() rebuilds *all* SUNDIALS state every call —
    // SUNContext, the N_Vector, CVODE memory, and (most expensively) the KLU
    // sparse linear solver with a fresh symbolic factorization. That fixed
    // per-call cost (~5.7/33.7/83.4 ms at 10K/50K/100K species) is negligible
    // against a long integration but dominates a hybrid splitting loop that
    // takes many *small* coupling steps. The warm path keeps these objects
    // alive on the simulator and re-enters via CVodeReInit, which reuses the
    // allocations and — critically — keeps the linear solver attached so KLU
    // does NOT redo its symbolic factorization (first_factorize stays 0); only
    // a cheap numeric refactor runs per step. Used only for the simple case
    // (no events, no sensitivities, no JAX Jacobian); the cold run() path is
    // unchanged for everything else. Set BNGSIM_NO_WARM_CVODE to force the cold
    // path (used by the microbench to measure the warm win).
    //
    // The guards are declared in dependency order so they destruct in reverse
    // (LS, A, cvode_mem, y freed before ctx) — matching the local-guard order
    // in run(). Heap-allocated (unique_ptr) so a cold-only simulator never
    // creates a SUNContext, and so &user_data is a stable pointer for CVODE.
    struct WarmCache {
        bool valid = false;
        SunContextGuard ctx; // declared first → freed last
        NVectorGuard y;
        CvodeMemGuard cvode_mem;
        SUNMatrixGuard A;
        SUNLinSolGuard LS;
        CvodeUserData user_data{nullptr}; // CVODE holds &user_data
        std::vector<double> codegen_param_buf;
        // Fingerprint of the configuration the persistent objects were built
        // for. Any mismatch forces a full teardown + rebuild before reuse.
        int ns = -1;
        double rtol = 0.0;
        double atol = 0.0;
        // Per-species atol the persistent objects were built with (issue #196).
        // Part of the fingerprint like every other tolerance: CVodeReInit does
        // not touch tolerances, so reusing memory built for a different vector
        // would silently integrate at the previous run's tolerances.
        std::vector<double> atol_vec;
        // Tracking depth the persistent objects were built with (issue #213).
        // In the fingerprint for the same reason as atol_vec: CVodeReInit does
        // not touch tolerances, so reusing memory that was put on
        // CVodeWFtolerances (or left off it) would integrate this run at the
        // previous run's rule.
        double atol_track_decades = 0.0;
        double max_step_size = -1.0;
        int max_steps = 0;
        std::string jacobian;
        std::string codegen_so_path;
        std::string codegen_c_source; // MIR-JIT source fingerprint (GH #78)
        bool force_dense = false;
        bool force_sparse = false;
        bool use_sparse = false;
        int linear_solver = LINEAR_SOLVER_DENSE;
        // The ordering asked for, as given (issue #2306): a kept KLU solver
        // keeps the symbolic analysis its ordering made, so a run that asks for
        // another builds its own.
        std::string klu_ordering;
        // And the code that name, or the variable, came to when the kept
        // solver was made: what a run that reuses it reports.
        int klu_code = -1;
    };
    std::unique_ptr<WarmCache> warm;

    Impl(NetworkModel &m) : model(m) {}

    // Resolve the codegen RHS (loading/caching the .so) and build the parameter
    // mirror the codegen function reads from; returns the RHS function pointer.
    // Shared by the cold run() and the warm path so the codegen ABI lives once.
    CVRhsFn setup_codegen_rhs(const SolverOptions &opts, CvodeUserData &user_data,
                              std::vector<double> &codegen_param_buf);

    // Build the dense/sparse linear solver into A_guard/LS_guard, attach it to
    // cvode_mem, and select + install the Jacobian callback. Mirrors the
    // linear-solver + Jacobian block of run(); shared by both paths so the
    // KLU/analytical/colored selection lives once.
    void setup_linsol_and_jac(void *cvode_mem, SUNContext ctx, N_Vector y, SUNMatrixGuard &A_guard,
                              SUNLinSolGuard &LS_guard, const SolverOptions &opts,
                              CvodeUserData &user_data, bool use_sparse, int ns,
                              int linear_solver_kind);

    int choose_linear_solver_kind(bool use_sparse, const SolverOptions &opts, int ns);

    // Warm fast path: persistent CVODE memory reused via CVodeReInit. Handles
    // only the no-events / no-sensitivity / non-JAX case (see WarmCache).
    Result run_warm(const TimeSpec &times, const SolverOptions &opts, bool use_sparse);

    // ─── What run_warm and run_held share (issue #2052) ─────────────────────
    //
    // The two set CVODE up, record a row and leave the model alike: these are
    // run_warm's own steps, taken out of it so the held engine calls the same
    // code rather than a copy of it.

    // A warm-path run's tolerances, as prepare_warm read them from the options
    // and the simulator's defaults.
    struct WarmSettings {
        double rtol;
        double atol;
        const std::vector<double> *atol_v;
    };
    // Validates a run's tolerances and Jacobian option, and builds the warm
    // cache for them or re-enters it (CVodeReInit at times.t_start, from the
    // model's state).
    WarmSettings prepare_warm(const TimeSpec &times, const SolverOptions &opts, bool use_sparse);
    // What every run on the warm cache resets before it steps.
    void begin_warm_run(const TimeSpec &times, const SolverOptions &opts, const WarmSettings &s);
    // Kept as the run lets its CVODE memory go, raised or returned (issue #1837).
    struct KeepWarmRoundoffSteps {
        Impl &impl;
        WarmCache &w;
        KeepWarmRoundoffSteps(const KeepWarmRoundoffSteps &) = delete;
        KeepWarmRoundoffSteps &operator=(const KeepWarmRoundoffSteps &) = delete;
        ~KeepWarmRoundoffSteps() { impl.keep_roundoff_steps(w.cvode_mem); }
    };
    // A warm-path run's result and the outputs of its rows.
    struct WarmRows {
        NetworkModel &model;
        WarmCache &w;
        Result &result;
        std::vector<std::pair<int, int>> ar_copyback;
        int n_obs;
        int n_func;
        bool functions = false;
        bool observables = false;
        bool use_codegen_outputs = false;
        std::vector<double> obs_buf;
        std::vector<double> func_out;
        WarmRows(NetworkModel &m, WarmCache &cache, Result &out, const SolverOptions &opts,
                 int n_out);
        // The row's observables and functions at (t_row, y); the functions'
        // values are returned.
        const double *fill(double t_row, double *y);
        // As fill, but only what the run records or reads itself (issue #2164):
        // null where it records no function.
        const double *outputs(double t_row, double *y);
        void record(int i, double t, double *y, const double *fvals, bool copy_back);
    };
    void leave_warm_model_at(double final_t, const double *y, int ns);
    // The watch for a step across a pole on the warm cache (issue #1339), and
    // the guard that gives CVODE the setup's tolerances back when the run ends,
    // for a later run without it.
    struct WarmPoleWatchOff {
        CvodeUserData &data;
        bool &valid;
        void *mem;
        SUNContext ctx;
        double rtol;
        double atol;
        const std::vector<double> &atol_v;
        int ns;
        bool on = false;
        WarmPoleWatchOff(const WarmPoleWatchOff &) = delete;
        WarmPoleWatchOff &operator=(const WarmPoleWatchOff &) = delete;
        ~WarmPoleWatchOff() {
            if (!on)
                return;
            try {
                apply_cvode_tolerances(mem, ctx, rtol, atol, atol_v, ns,
                                       data.atol_tracking.active() ? cvode_tracking_ewt : nullptr);
            } catch (...) {
                // CVODE still has the watch's weight function: the next run
                // builds its solver afresh.
                valid = false;
            }
            data.pole_watch = nullptr;
        }
    };
    // Installs the watch where the model has a pole guard.
    void watch_poles(PoleGuardWatch &watch, WarmPoleWatchOff &off) {
        if (model.pole_guards().empty())
            return;
        WarmCache &w = *warm;
        off.on = true;
        pole_watch_install(watch, pole_plan_now(), w.user_data, w.cvode_mem, w.y, w.rtol, w.atol,
                           w.atol_vec);
    }

    // ─── The held engine (issue #2052) ──────────────────────────────────────
    //
    // A run on a held copy's branch slots, with its own loop (held_engine.cpp)
    // over the warm cache: CVODES under the Integrator interface, and the
    // rows, flips and refusals under held::Host. Both are defined below
    // run_warm, whose steps they share.
    // Cached compiled ExprTk expression ids for held-engine roots, gradients,
    // dependents, and D8 refusals (issue #2055), so warm runs never recompile.
    std::unordered_map<std::string, int> held_expr_cache;
    int compile_held_expr(const std::string &text) {
        auto it = held_expr_cache.find(text);
        if (it != held_expr_cache.end())
            return it->second;
        const int id = model.evaluator().compile(text);
        held_expr_cache.emplace(text, id);
        return id;
    }

    class HeldClock;
    class HeldStepScreen;
    class HeldTimers;
    class HeldFrames;
    class HeldColumns;
    class CvodesIntegrator;
    class HeldEventRuntime;
    class HeldRows;
    class HeldEnds;
    class HeldPlainRows;
    class HeldColumnRows;
    class HeldColumnsHost;
    class HeldHost;
    class HeldRunParts;
    class HeldMarch;
    class HeldMarchEngine;
    class HeldStepper;
    // Drops what the last call left for SUNDIALS' error handlers and the callbacks: at the start of
    // a run.
    static void begin_solver_calls();
    HeldRootRuntime compile_held_roots(const HeldPlan &plan);
    Result run_held(const TimeSpec &times, const SolverOptions &opts, const HeldPlan &plan,
                    bool use_sparse);
    // A held run with forward-sensitivity columns: run()'s own setup, rows
    // and teardown for a sensitivity run, with the held loop between them over
    // CVODES and its columns. Defined beside run(), whose steps it shares.
    Result run_held_columns(const TimeSpec &times, const SolverOptions &opts, const HeldPlan &plan,
                            bool use_sparse);
    // Its steps: the records an earlier run kept, cleared; the columns refused ahead of
    // the run; and the state, the columns and the events left for the next run.
    void begin_held_columns_records(const double *y_start, int ns);
    void refuse_held_columns_ahead(SensitivityState &sens, const HeldPlan &plan, double t_start,
                                   double *y, CvodeUserData &user_data);
    void leave_held_columns_at(double final_t, const TimeSpec &times, const SolverOptions &opts,
                               const double *last_row, const CvodeUserData &user_data,
                               SensitivityState &sens, HeldRunParts &parts,
                               const std::vector<double> *before_jump);
    // What every cold run clears of the records an earlier run kept, and the
    // largest the species have been, from the start (issue #1025).
    void begin_run_records(const double *y_start, int ns);

    // ─── Cold-path run() setup steps ────────────────────────────────────────
    // Named boxes for the sequential configuration run() performs before it
    // starts stepping (GH #109). Each owns one block of the former inline
    // body, with the reasoning that block carried; run() reads as the sequence
    // of these calls followed by the integration loop. None of them changes
    // behavior — they are the same statements in the same order.

    // ns == 0: no ODE state to integrate, so there is no CVODE setup at all.
    Result run_algebraic_only(const TimeSpec &times);

    // Dense vs sparse (KLU) matrix decision, including the two force flags.
    bool choose_use_sparse(const SolverOptions &opts, int ns) const;
    bool fill_routed_dense(const SolverOptions &opts, int ns) const;

    // Create the SUNContext / state vector / CVODE memory, seed y from the
    // model, wire the (cached) codegen RHS into user_data, and apply the
    // tolerances and step limits. The RAII guards stay owned by run() (their
    // declaration order there is the teardown order), so they are filled in
    // place here rather than returned.
    void create_cvode_core(const TimeSpec &times, const SolverOptions &opts, int ns, double rtol,
                           double atol, const std::vector<double> &atol_v, int max_steps,
                           SunContextGuard &ctx, NVectorGuard &y, CvodeMemGuard &cvode_mem,
                           CvodeUserData &user_data, std::vector<double> &codegen_param_buf);

    // Resolve the per-species absolute tolerance in force for one run (issue
    // #196): the run's own vector when it has one, else the simulator-level
    // vector set by set_tolerances, else empty — which means the scalar atol
    // and CVodeSStolerances, exactly as before #196.
    const std::vector<double> &resolve_atol_vec(const SolverOptions &opts) const {
        return opts.atol_vec.empty() ? atol_vec : opts.atol_vec;
    }

    // Reject an unknown opts.jacobian, and reject the two strategies that ask
    // for something this model/request cannot supply. Also copies the JAX
    // callback into user_data.
    void validate_jacobian_option(const SolverOptions &opts, CvodeUserData &user_data);

    // Resolve the requested sensitivity columns, seed s(0), and hand CVODES its
    // sensitivity problem. Fills `sens`, whose arrays back raw pointers in
    // user_data and in CVODES for the rest of the run.
    // ``times`` is read only for the integration horizon, which sets the time
    // scale of the issue #177 sensitivity error floor.
    void setup_forward_sensitivities(const TimeSpec &times, const SolverOptions &opts, int ns,
                                     double rtol, double atol, const std::vector<double> &atol_v,
                                     N_Vector y, CvodeMemGuard &cvode_mem, CvodeUserData &user_data,
                                     SensitivityState &sens);

    // ── Sensitivity error floor (issue #177) ─────────────────────────────
    // Decide whether the floor is armed for this run and size its scratch.
    void setup_sens_error_floor(const SolverOptions &opts, int ns, double rtol, double horizon,
                                CvodeUserData &user_data, SensitivityState &sens);

    // Re-derive atolS from the magnitudes actually being summed at (t, y, s)
    // and hand the result back to CVODES. No-op unless the floor is armed.
    void refresh_sens_error_floor(void *cvode_mem, double t, N_Vector y, CvodeUserData &user_data,
                                  SensitivityState &sens, int ns);

    // Attach cvode_event_root_fn as CVODE's root function, and silence the
    // benign tiny-step warning a discontinuity root provokes.
    void register_roots(void *cvode_mem, SUNContext ctx, int n_roots, int n_restart_roots,
                        int n_stop_roots = 0);

    // Size the Result and its (optional) sensitivity blocks, and name every axis.
    void allocate_run_result(Result &result, const SolverOptions &opts, int n_out, int n_sens_p,
                             int n_sens_ic);

    // Copy CVODE's counters into the Result's solver_stats block. Used by the
    // warm path too — the two recorded the same counters in the same order.
    void record_solver_stats(void *cvode_mem, SUNLinearSolver ls, Result &result);

    // The adaptive dense solver's BLAS-factorization count when this run began, so
    // SolverStats::n_dense_blas_factorizations stays per-run when a continuing
    // warm run keeps the solver's count (SolverOptions::continues_trajectory).
    // 0 on every path that starts from a fresh or reset count.
    long blas_factor_base = 0;

    // What the narrowed retry put back (CvodeUserData::clamp_kept, issue
    // #1661) on the trajectory the last run that returned left, for a run that
    // continues it (SolverOptions::continues_trajectory), on either path (issue
    // #1826). The cold path builds its user data per call, and
    // record_clamp_tolerances clears the marks there, so each run_until leg of a
    // model with an event, roots or sensitivities read every slot at 0 again
    // until it passed the threshold once more, and the legs drifted from the one
    // run: V(40) = -93.56 for -69.95 at ExactAtol(1e-4). Not kept by a run that
    // raises: the attempt that retries it (GH #176) starts from the run before.
    std::vector<char> trajectory_clamp_kept;

    // A run's marks to start from: the trajectory's where it continues one,
    // none otherwise.
    void start_clamp_kept(const SolverOptions &opts, CvodeUserData &data) const {
        if (opts.continues_trajectory &&
            trajectory_clamp_kept.size() == static_cast<std::size_t>(data.model->n_species()))
            data.clamp_kept = trajectory_clamp_kept;
        else
            data.clamp_kept.clear();
    }

    // Keeps a run's marks as the trajectory's where the run returns, by
    // whichever of its returns (issue #1826).
    struct KeepClampKept {
        Impl &impl;
        const CvodeUserData &data;
        const int uncaught = std::uncaught_exceptions();
        KeepClampKept(Impl &i, const CvodeUserData &d) : impl(i), data(d) {}
        KeepClampKept(const KeepClampKept &) = delete;
        KeepClampKept &operator=(const KeepClampKept &) = delete;
        ~KeepClampKept() {
            if (std::uncaught_exceptions() != uncaught)
                return;
            try {
                impl.trajectory_clamp_kept = data.clamp_kept;
            } catch (...) {
                impl.trajectory_clamp_kept.clear();
            }
        }
    };

    // Publish the final state (and the forward-sensitivity carry-over seed)
    // back onto the model for the next action in a multi-action sequence.
    // `end` is what the run says of its end beyond the time (its `before` alone, where the
    // switches there jumped the columns).
    void write_final_state_back(const SolverOptions &opts, int ns, const double *y_data,
                                double final_t, const SensitivityState &sens,
                                NetworkModel::SensSeedEnd end = {});

    // ─── Forward-sensitivity jumps at a discontinuity ───────────────────────
    // The two places a sensitivity column has to jump rather than be
    // integrated: across an event's assignments (GH #212, plus the issue #49
    // event-time term) and across a switch-time crossing (issue #48). Both
    // were function-scope lambdas in run() (GH #135); they touch none of the
    // event bookkeeping the stepping loop writes (trigger_was_true /
    // pending_events / event_dormant / event_rng), so unlike the firing
    // lambdas they need no shared mutable state to move out.
    //
    // `sens` carries what used to be six separate captures. run()'s
    // `wants_sensitivity` is not among them: it is
    // `!param_names.empty() || !ic_species_names.empty()` and `sens.n_total`
    // is the sum of those two sizes, so the lambdas' `!wants_sensitivity ||
    // n_sens == 0` guard was testing one condition twice.

    // Put the model's parameters back on the nominal point CVODES' last
    // finite-difference probe left them off. Every derivative either jump
    // reads is taken there, so both call this first.
    void restore_nominal_params(const SensitivityState &sens);

    // Read s⁻ out of CVODES at t_evt. MUST run before the caller's
    // CVodeReInit — see the ordering note on apply_event_sensitivity_jump.
    // `at_run_start`: before CVODES has taken a step there is nothing to
    // interpolate, and s⁻ is the seed CVodeSensInit1 was given, still in
    // sens.yS (issue #717).
    std::vector<std::vector<double>> capture_event_sens(void *cvode_mem, int ns, double t_evt,
                                                        SensitivityState &sens,
                                                        bool at_run_start = false);

    // Put an unjumped s back into CVODES after a bare CVodeReInit (issue #146).
    // The counterpart of capture_event_sens for a root that changes nothing:
    // the columns are continuous across it, but CVodeReInit rewinds only the
    // state stepper, so the sensitivity solver must still be restarted at the
    // same instant or it resumes from the interrupted step's end.
    void resume_sens_after_reinit(void *cvode_mem, int ns,
                                  const std::vector<std::vector<double>> &s_at_reinit,
                                  SensitivityState &sens);

    // ── Comoving sensitivity columns (issue #545; see ComovingFrames) ──────
    // Enable them for this run when the .so carries the cases and no event will
    // restart the integration. A state-switch root converts its columns inside its
    // own jump, a discontinuity root in the root handler.
    void setup_comoving_frames(SensitivityState &sens, int ns, int n_event_roots,
                               CvodeUserData &user_data);
    // f(t, y) from the interpreted evaluator, with the species synced first.
    void comoving_rhs(double t, const double *y, int ns, std::vector<double> &out);
    // Issue #891: whether a stop at *t* would lose more of its jump than
    // kStopLossShare of the tolerance, read on *y* with the right-hand side
    // CVODE steps with (run_rhs_fn).
    bool stop_would_lose(void *cvode_mem, double t, N_Vector y, int ns, double rtol, double atol,
                         const std::vector<double> &atol_v);
    // The right-hand side CVODE was given, compiled or interpreted
    // (create_cvode_core), for what reads it outside CVODE (stop_would_lose).
    CVRhsFn run_rhs_fn = nullptr;
    // Issue #1192: the step CVODE takes next, where the step it has just taken
    // settles it, read where CVODE does not report it (after a stop or a root
    // it returned on, it reports the step just taken). After a step that
    // failed first (*failed*), the step just taken: CVODE does not let the one
    // after a failure grow. Else, where that step's own error estimate buys
    // as much growth as CVODE lets a step have (kFirstStepGrowth after the
    // first step of a stretch, kStepGrowth after any other), that much, and
    // no more than *hmax* (0: none). NaN where the estimate buys less: what
    // CVODE takes then turns on an order change it does not report.
    double settled_next_step(void *cvode_mem, N_Vector y, LookScratch &scratch, bool failed,
                             double hmax);
    // Issue #998: for a step from *tn* to *end*, whether CVODE's error test
    // would fail it at its end (kLookFails: *end_fails*, then NaN); else the
    // first of kLooksInsideAt, as parts of the step, where a step from *tn*
    // would fail it (kLookFails); NaN where none would. Each place is read on
    // the state CVODE's history predicts there, against the rate it predicts.
    // A place where one of *residuals* (the state-switch residuals, those
    // *hold* holds left out) is on the other side from where it is at *tn*
    // and at *end* counts as one too: CVODE's root search, which reads a
    // step's two ends, does not see that pair of crossings.
    double changes_inside(void *cvode_mem, N_Vector y, int ns, double tn, double end,
                          LookScratch &scratch, bool &end_fails, const std::vector<int> &residuals,
                          const StateSwitchHold *hold, bool reads_rate);
    // f on the branch every crossing stop at t was approached on: each stop's clock
    // put back across its threshold, the way the #48 jump reads f⁻. The evaluator
    // is left on the true state.
    void comoving_rhs_before_stops(double t, const double *y, int ns,
                                   const std::vector<CrossingStop> &stops, size_t first,
                                   double t_eps, std::vector<double> &out);
    // V → S for every comoving column of `cols`, against the f the columns were
    // integrated with; every column is plain afterwards.
    void comoving_leave(SensitivityState &sens, int ns, double *const *cols,
                        const std::vector<double> &f_before);
    // Issue #760. Whether a plain column would enter ahead at a restart at `t`:
    // the next switch time still to come moves it at the c of one of its cases,
    // and that case's crossing is approached through a singular power.
    // `frames_end` says the frames that are active now will have been left by
    // then, so a column in the frame it would enter is counted too.
    bool comoving_wants_ahead(SensitivityState &sens, double *const *cols, double t,
                              bool frames_end = true);
    // After a restart at `t`: has the run take its stops for the comoving
    // columns on the stretch to the next crossing.
    void comoving_ask(SensitivityState &sens, double t);
    // Whether every column in a frame moves the next switch time at its
    // frame's own c: the frames can then run on to that crossing.
    bool comoving_frames_own_next(SensitivityState &sens, double *const *cols, double t);
    // Refuses a restart at `t` that comes too soon after the crossing the
    // active frames were entered at (kComovingMinStretch).
    void comoving_check_age(const SensitivityState &sens, double t);
    // Enter those columns, V = S + c·f_after, with `f_after` the f at the stop
    // the run took for it. Returns how many entered.
    int comoving_enter_ahead(SensitivityState &sens, int ns, double *const *cols, double t,
                             const std::vector<double> &f_after, bool frames_end = true);
    // Before a crossing's jump: S⁻ → V = S⁻ + c·f_before for every parameter column
    // whose ∂t*/∂p there matches one of its emitted cases to `rel_tol`, with the
    // emitted c. V is continuous across the crossing, so an entered column takes no
    // jump — the caller skips it. `f_after` is the f⁺ the jump reads, kept so a
    // second crossing at this instant leaves V for exactly the S⁺ the jump makes;
    // `f_instant` is kept for reading S at this instant.
    int comoving_enter(SensitivityState &sens, int ns, double *const *cols, double t,
                       const std::vector<double> &f_before, const std::vector<double> &f_after,
                       const std::vector<double> &f_instant, const std::vector<double> &dtstar_dp,
                       double rel_tol);
    // Issue #958: on a run whose frames are off for its events, refuses the
    // crossing at `t` where a column would have entered one for a power that
    // is singular at the run's values.
    void comoving_refuse_without_a_frame(const SensitivityState &sens, double t,
                                         const std::vector<double> &dtstar_dp, double rel_tol);
    // The same asked of every switch time the run has, before it starts, so
    // that a closing edge is refused before the plain column is carried up to it.
    void comoving_refuse_ahead_without_a_frame(const SensitivityState &sens);
    void comoving_refuse_without_a_case(const SensitivityState &sens, double t,
                                        const std::vector<double> &dtstar_dp);
    void comoving_refuse_ahead_without_a_case(const SensitivityState &sens);
    // Issue #2054: refuses, ahead of a held run, a column that would be in a
    // frame at an instant of its plan where another switch is the edge of a
    // singular power that the column moves at another rate.
    void held_refuse_a_frame_that_keeps_a_power(const SensitivityState &sens, const HeldPlan &plan);
    // Issue #948: refuses a column, parameter or initial-condition axis, with a
    // nonzero row of a counter species under a power that is singular at the
    // run's values. `cols` holds all n_total columns.
    void comoving_refuse_a_moved_counter(const SensitivityState &sens, double *const *cols,
                                         double *const *rates, double t);
    // The same, where the run starts at (t, y): on the columns it starts with,
    // and on the rate at which each leaves 0 there (its own right-hand side).
    void comoving_refuse_counters_moved_at_start(SensitivityState &sens, int ns, double t,
                                                 double *y, CvodeUserData &user_data);
    // S = V − c·f for an output at t: comoving columns are copied into `scratch`
    // and their pointers redirected there, so sens.yS keeps the V CVODES integrates.
    void comoving_read_plain(SensitivityState &sens, int ns, double t, const double *y,
                             std::vector<const double *> &ptrs,
                             std::vector<std::vector<double>> &scratch);
    // sens.yS back to S at the end of the run, for the carry-over seed.
    void comoving_finish(SensitivityState &sens, int ns, double t, const double *y);

    // Jump dx/dθ across an event's assignments and resume CVODES from it.
    // `at_run_start` marks the SBML L3 §3.4.5 t=0 fire, where the trigger was
    // already satisfied when the run began: the fire is pinned to t_start
    // rather than located, so ∂t*/∂θ is 0 there and must not be differentiated
    // (the same reason issue #49's detector drops a crossing at or before
    // t_start). `fired` is the batch the root located, which sets ∂t*/∂θ.
    // `executed` is what the batch then did, in order (issue #722). `clocks`
    // names the clock crossings on the same instant (issue #767).
    void apply_event_sensitivity_jump(const SolverOptions &opts, void *cvode_mem, int ns,
                                      double t_evt, const std::vector<int> &fired,
                                      const std::vector<ExecutedEventFire> &executed,
                                      const std::vector<double> &x_minus,
                                      const std::vector<std::vector<double>> &s_minus,
                                      SensitivityState &sens, bool at_run_start = false,
                                      const ClockCrossingsAtEvent &clocks = {});

    // Sync the model's live evaluation state to (t, x): species concentrations,
    // observables, functions, and the rateOf buffer a trigger may read (GH
    // #106). Every finite difference of a trigger residual is taken through
    // this, so all of them see the same picture of the model.
    void sync_model_at(double t, const double *x, int ns) { sync_model(model, t, x, ns); }
    // Issue #1623: (t, x) synced only as far as the state switches' residuals
    // read it (residual_plan): the species, and the observables and function
    // groups the residuals read. Every other slot keeps what it had, so a
    // caller syncs the whole model before anything else reads it. The whole
    // model where the plan is not set or is `full`.
    void sync_residuals_at(double t, const double *x, int ns);
    NetworkModel::ReadPlan residual_plan;
    bool residual_plan_set = false;

    // Issue #926. Refuses a sensitivity run that is held on a state-switch
    // surface with the flows on both sides pointing into it. See the definition.
    // `ask`, where given, is one flag per switch: only those set are read.
    // `at_root` takes the state for on the surface whatever the tolerance.
    // `band_out`, where given, gets the tolerance's band of each switch read.
    void refuse_slide_along_state_switch(
        double t, const double *x, int ns,
        const std::vector<const NetworkModel::StateSwitch *> &switches, double rtol, double atol,
        const std::vector<double> &atol_v, const std::vector<char> *ask = nullptr,
        bool at_root = false, std::vector<double> *band_out = nullptr,
        std::vector<std::array<double, 3>> *last_seen = nullptr, bool *pending = nullptr);

    // Issue #1548. What a run keeps of each switch's residual between outputs,
    // one entry per switch: whether it has been read off its surface by more
    // than its band, the most it has been off, and the bar it was last held to;
    // its ∂g/∂x and ∂g/∂t, kept while it stays near its surface; and, while it
    // rests there, from when, when its jump was last read, what that jump moves
    // per tolerance unit and unit of time, and the faster of the flows that
    // carry the residual onto its surface from either side. Then the work
    // vectors a reading uses, sized once a residual is first read.
    struct RestWatch {
        std::vector<char> arrived;
        std::vector<double> largest;
        std::vector<double> bar;
        std::vector<std::vector<double>> grad;
        std::vector<double> gt;
        std::vector<double> rest_since;
        std::vector<double> probed_t;
        std::vector<double> ratio;
        std::vector<double> carry;
        std::vector<double> xv, f, xw, near_f, far_f;
        void size(std::size_t n) {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            arrived.resize(n, 0);
            largest.resize(n, 0.0);
            bar.resize(n, 0.0);
            grad.resize(n);
            gt.resize(n, 0.0);
            rest_since.resize(n, nan);
            probed_t.resize(n, nan);
            ratio.resize(n, 0.0);
            carry.resize(n, 0.0);
        }
    };
    // Issue #1548. An event's assignments, executed at t, have left the state
    // at x. A switch whose residual reads a species they wrote, and that they
    // left exactly on its surface (a species set to the 0 its gate reads), has
    // its branch from the model there, as one that starts on its surface does,
    // so it is asked about again only once it has been off it. `written` marks
    // the species the assignments wrote.
    void note_event_on_state_switch(double t, const double *x, int ns,
                                    const std::vector<char> &written,
                                    const std::vector<const NetworkModel::StateSwitch *> &switches,
                                    RestWatch &watch);
    // Issue #1548. Refuses a run whose state has come to rest, at t, on a
    // state-switch surface it arrived at from off it, where the run's
    // tolerances cannot say which side it is on and the branches differ. See the
    // definition. t is an output, the start, or a time the run stopped at in
    // between (issue #1589). `t_prev` is the output before t (t itself at the
    // start), and `evaluated` says the model's observables and functions were
    // just evaluated at (t, x), with nothing since (no rateOf buffer, no
    // assignment rule copied into x).
    void refuse_rest_on_state_switch(double t, double t_prev, double t_end, bool evaluated,
                                     const double *x, int ns,
                                     const std::vector<const NetworkModel::StateSwitch *> &switches,
                                     double rtol, double atol, const std::vector<double> &atol_v,
                                     const AtolTracking &tracking, RestWatch &watch,
                                     const std::vector<int> &slid = {});

    // Issue #928. Whether a run is pinned on a state-switch surface, and if
    // so, the state put across it and the integrator restarted there.
    // `t_batch` is where the batch of steps that has just ended started.
    // `since` is the run's, one entry per switch: the time from which a
    // residual has been seen pinned. With `refuse`, for a run that carries
    // sensitivities, a pinned state ends the run instead (issue #952), once it
    // has been seen pinned over `since_steps`' worth of steps: the run's count
    // of steps when each residual was first seen there. `ask` as above. With
    // `sens`, a pinned state at a surface the right-hand side is continuous
    // across is carried over as a plain run's is, its columns unchanged
    // (issue #1229), where nothing else the run roots on turns with it; one at
    // a jump, or one whose carry would take a jump or an event with it, ends
    // the run. See the definition.
    bool carry_across_stalled_state_switch(
        void *cvode_mem, double t, double t_batch, N_Vector y, int ns,
        const std::vector<const NetworkModel::StateSwitch *> &switches, std::vector<double> &since,
        bool refuse, std::vector<long> *since_steps = nullptr,
        const std::vector<char> *ask = nullptr, SensitivityState *sens = nullptr);
    // The columns across a carry over one continuous surface (issue #1285):
    // the carry's move of the state taken as the jump it is, at the crossing.
    // See the definition.
    void carry_columns(double t, int ns, const std::vector<double> &x,
                       const std::vector<double> &f_at_x, const std::vector<double> &f_carried,
                       const NetworkModel::StateSwitch &sw, std::size_t n_stalled,
                       std::vector<std::vector<double>> &s, const SensitivityState &sens);

    // dg/dt along the flow at (t, x) — the denominator of dt*/dθ.
    // Fills `gx_out` (∂g/∂x, sized ns, zero off `support`) and `scale_out`
    // (Σ|term|), and leaves the model synced at (t, x).
    //
    // `bend_out`, where given: how far apart the two halves of each difference
    // are, in the units of the partial it gives, for each species and, last,
    // for the time. 0 to rounding across a line, and as large as the partial
    // where the residual steps between them.
    double residual_flow(int gidx, const std::vector<int> &support, double t, int ns,
                         const std::vector<double> &x, const std::vector<double> &f,
                         std::vector<double> &gx_out, double &scale_out,
                         std::vector<double> *bend_out = nullptr);

    // What the run's tolerances leave a residual off by where its root is
    // found at (t, x), with ∂g/∂x `gx` over `support` and the flow `f` the state
    // came with (issue #1025). `one_step` is one step's tolerances, what a
    // pair is refused within. `window` is a generous measure of the error the
    // run has added up, what a pair is confirmed within, and never less.
    // `tight_floor` is one step's at the tighter run's tolerances over the
    // largest the species have been. Leaves the model synced at (t, x).
    struct Allowance {
        double one_step = 0.0;
        double window = 0.0;
        double tight_floor = 0.0;
    };
    Allowance residual_allowed(void *cvode_mem, double t, int ns, const std::vector<double> &x,
                               const std::vector<double> &f, const std::vector<double> &gx,
                               const std::vector<int> &support, double step);
    // After a run that kept pairs to confirm: runs it again plain at a
    // hundredth of its tolerances on a copy of the model from `y_start`, and
    // refuses where an order is not confirmed (issue #1025).
    void confirm_orders(const TimeSpec &times, const SolverOptions &opts,
                        const std::vector<double> &y_start, double rtol, double atol,
                        const std::vector<double> &atol_v, int max_steps,
                        const WallClockBudget &budget);

    // ∂t*/∂θ at a located crossing of the surface g = 0, by the implicit
    // function theorem (issue #144, reused for the rate-law switches of issue
    // #150). `gidx`/`support` are the residual and the species a difference of
    // it has to perturb; `subject` names the crossing in the tangency refusal
    // ("event 'E1' crosses its trigger"). Throws on a tangential crossing.
    void residual_dtstar(int gidx, const std::vector<int> &support, const std::string &subject,
                         double t_evt, int ns, const std::vector<double> &x_minus,
                         const std::vector<double> &f_minus,
                         const std::vector<std::vector<double>> &s_minus,
                         const SensitivityState &sens, std::vector<double> &tau_out);
    // Its last step, the quotient, with the refusal of a tangential crossing.
    static void divide_by_flow(const std::string &subject, double t_evt,
                               const std::vector<double> &shift, double flow, double scale,
                               std::vector<double> &tau_out);
    // What residual_dtstar divides: for each column, how the residual moves
    // with it at the crossing, ∂g/∂x·s + ∂g/∂θ, and in `size_out` the size of
    // the terms that makes of. And the residual's flow, and the scale of its
    // terms. Does not throw on a tangential crossing: a state that sits on its
    // surface has a shift, 0 where the surface moves with it, and no flow.
    //
    // `crossed_out`, where given: what the differences these are made of ran into.
    struct Crossed {
        // The residual is as good as a straight line across each of them. Where it
        // steps or bends inside one, none of the three is a derivative.
        bool straight = false;
        // One species alone moves the residual. Then the quotient is right whatever
        // the residual does there, `floor(X) >= 3` included: X is at one value at the
        // crossing, and its difference, the step's height over its width, cancels.
        bool by_one_species = false;
    };
    double residual_shift(int gidx, const std::vector<int> &support, double t_evt, int ns,
                          const std::vector<double> &x_minus, const std::vector<double> &f_minus,
                          const std::vector<std::vector<double>> &s_minus,
                          const SensitivityState &sens, std::vector<double> &shift_out,
                          std::vector<double> &size_out, double &scale_out,
                          Crossed *crossed_out = nullptr);

    // The event-trigger entry point to residual_dtstar. Returns false when this
    // event has no usable residual, in which case the caller leaves ∂t*/∂θ at
    // whatever the issue #49 detector supplied (zero for a fixed-time event).
    bool state_trigger_dtstar(int event_idx0, double t_evt, int ns,
                              const std::vector<double> &x_minus,
                              const std::vector<double> &f_minus,
                              const std::vector<std::vector<double>> &s_minus,
                              SensitivityState &sens, std::vector<double> &tau_out);
    // The same where the trigger steps at the crossing (issue #1804): the
    // crossing is looked for again with each column's things moved.
    std::vector<double> stepping_trigger_dtstar(int event_idx0, double t_evt, int ns,
                                                const std::vector<double> &x_minus,
                                                const std::vector<double> &f_minus,
                                                const std::vector<std::vector<double>> &s_minus,
                                                SensitivityState &sens);

    // Jump dx/dθ across a switch-time crossing and restart both steppers at
    // the kink.
    void apply_switch_sensitivity_jump(void *cvode_mem, N_Vector y, int ns, double t_evt,
                                       const SwitchTimeSens &sw, SwitchJumpScratch &scratch,
                                       SensitivityState &sens, const RootSignWatch &roots);

    // Add the saltation jump of a state-dependent rate-law switch to `s` in
    // place (issue #150). `batch` is every switch whose residual root fired at
    // this instant — usually one, and several when one crossing is written more
    // than one way (issue #153); the caller re-seeds CVODES from `s` afterwards.
    // Throws on a tangential crossing, when the two branches cannot be told
    // apart at x(t*), or when a batch does not resolve to a single crossing.
    // The end of the step CVODE found a root in, read before the restart that
    // rewinds it (issue #1285).
    struct RootStepEnd {
        double t = 0.0;
        std::vector<double> x;
        // Where the root's crossing was found inside the step (issue #1456):
        // the step's start and its columns there, the corner, and the step's
        // states at kRootStepGrid + 1 even points from the start to the
        // corner and at the root. Empty where it was not read.
        double t_start = 0.0;
        double t_corner = 0.0;
        double t_root = 0.0;
        std::vector<std::vector<double>> s_start;
        std::vector<std::vector<double>> x_grid;
        std::vector<double> x_root;
    };
    // Read what columns_over_root_step needs from the step CVODE found a root
    // in, before the restart rewinds it (issue #1456). See the definition.
    void read_root_step(void *cvode_mem, int ns, double t_root, const std::vector<int> &residuals,
                        SensitivityState &sens, RootStepEnd &out);
    // The columns at that root, integrated again over the step from its start.
    // See the definition.
    bool columns_over_root_step(void *cvode_mem, int ns, double rtol, const RootStepEnd &step,
                                const SensitivityState &sens,
                                std::vector<std::vector<double>> &out);
    // `root_step_end` is that step's end, or null.
    void
    apply_state_switch_sensitivity_jump(void *cvode_mem, N_Vector y, int ns, double t_evt,
                                        const std::vector<const NetworkModel::StateSwitch *> &batch,
                                        std::vector<std::vector<double>> &s, SensitivityState &sens,
                                        const RootStepEnd *root_step_end = nullptr);
    // Move `s` with the state where a crossing restarts past its surface, from
    // x(t*) `past` along the flow beyond it (issues #1285, #1454). `s_before`
    // is the columns before a jump's saltation term, null where there is
    // none. See the definition.
    void columns_past_surface(void *cvode_mem, int ns, double t_evt, const std::vector<double> &x,
                              const std::vector<double> &f0, double dt, double past,
                              std::vector<std::vector<double>> &s, const SensitivityState &sens,
                              const std::vector<std::vector<double>> *s_before = nullptr);
    // The columns' share of a restart past a crossing that keeps the time
    // where the right-hand side reads the time (issue #1455). See the
    // definition.
    void columns_for_kept_time(double t_evt, int ns, const std::vector<double> &x_restart,
                               double dt, const std::vector<double> &tau,
                               std::vector<std::vector<double>> &s, const SensitivityState &sens,
                               const std::vector<double> *x_on = nullptr);
    // Whether the step CVODE found a root of `batch` in ran on across another
    // switch's surface too (issue #1285). See the definition.
    bool root_step_ran_past(const RootStepEnd *root_step_end, int ns, double t_evt,
                            const std::vector<double> &x,
                            const std::vector<const NetworkModel::StateSwitch *> &batch);
    // The reactions whose rate law reads each registered switch, for this run
    // (SensitivityOptions::state_switch_reactions, issue #763). A switch with
    // no entry is judged over the whole right-hand side, as before; an empty
    // entry means no rate law reads it.
    std::unordered_map<const NetworkModel::StateSwitch *, std::vector<int>> state_switch_rxns;
    // Every state switch registered for this run, so a crossing can find the
    // others its own probe pair straddles (issue #763).
    std::vector<const NetworkModel::StateSwitch *> state_switch_all;
    // Issue #1279: the rate-law equalities over state this sensitivity run roots
    // the leaving of, in root order. Empty unless the run has sensitivity
    // columns and the model has such an equality. One over quantities only
    // events write (BIOMD0000000301's `pulse_flag == 1`) never roots: an
    // event's restart reads the root afresh.
    struct HeldEquality {
        std::string condition;
        int residual_expr_idx = -1;
        std::vector<int> reactions;               // whose rate law reads it
        std::vector<int> species;                 // its residual reads
        std::vector<std::string> inner_residuals; // of the switches written inside it
    };
    std::vector<HeldEquality> held_equalities;
    // The last restart with sensitivity columns at a time no requested column
    // moves, and the last at one that one does (issues #1279, #1445): an event
    // batch, a #48 switch time, or a crossing stop. A state left on a surface it
    // leaves at once after a fixed restart held the branch for no time, unless
    // a moving restart shares the instant: its jump reads the flow after it
    // with the state still on the surface (an event's f⁺, a switch's f_jump).
    // Events and stops share the pair. Kept apart, a fixed one of either kind
    // covered a leaving a moving one on its instant had jumped wrong: a moving
    // event fires on the stop placed at its trigger time, and a fixed event can
    // share its instant with a moving clock switch.
    double last_fixed_restart_t = std::numeric_limits<double>::quiet_NaN();
    double last_moving_restart_t = std::numeric_limits<double>::quiet_NaN();
    // Issue #1279: refuse, at a root of held equality `k` at `t_x`, a leaving
    // that changes the rate laws reading it where no jump at that instant does.
    void judge_held_equality_exit(int ns, std::size_t k, double t_x, const double *x_after,
                                  const std::vector<double> *on_t, const std::vector<double> *on_y,
                                  double t_step_start, double t_tol, double t_start,
                                  const std::vector<int> &root_info, int ss_base);
    // The switches whose jump a recent restart applied, each with the time of
    // that restart (issue #763): a crossing that follows closely enough for its
    // probe pair to cross one of them again would read that jump a second time.
    std::vector<std::pair<const NetworkModel::StateSwitch *, double>> state_switch_consumed;

    // Issues #946, #945: what a state-dependent switch cannot share its instant
    // with. Every rate-law crossing on a clock that the run stops at, fitted or
    // fixed, and not a stop the run takes for a comoving frame, where no rate
    // law switches.
    std::vector<double> clock_instants;
    // Parallel to it: whether a requested parameter moves that crossing's time,
    // and the counter species it is on, −1 for literal time. A counter moves
    // with its own column too, which is read where the crossing is asked about.
    std::vector<char> clock_instant_moves;
    std::vector<int> clock_instant_species;
    // What the counter reads there, for a crossing on one.
    std::vector<double> clock_instant_threshold;
    // The tolerances of the run under way, which say how well a state
    // crossing's time is known.
    double run_rtol = 0.0;
    // Whether the right-hand side reads the clock, for this run (issue #1455):
    // where it does not, a restart that keeps the time moves nothing. Walked
    // at the first crossing that asks, not at every run's start, where the
    // walk cost a run with no crossing 1.3 ms of its first call.
    int run_reads_clock_known = -1;
    bool run_reads_clock() {
        if (run_reads_clock_known < 0) {
            run_reads_clock_known = model.state_reads_clock() ? 1 : 0;
        }
        return run_reads_clock_known != 0;
    }
    double run_atol = 0.0;
    std::vector<double> run_atol_vec;
    // Where the run under way started: its time so far is counted from here,
    // not from t = 0.
    double run_t_start = 0.0;
    // And how long it is.
    double run_span = 0.0;
    // The largest |x| each species has had at a point the run has read so
    // far (issue #1025). An error made where a species was large is carried
    // to where it is small: V = sin(t) at its crossing near π is 1e-7 and
    // its error is what it took on at 1.
    std::vector<double> run_x_max;
    // The species whose rate is one constant wherever the run goes, read from
    // three probes of the right-hand side at shifted states and times: a
    // counter clock, BNGL's `Time` species, a species nothing makes or uses.
    // BDF integrates such a species exactly, so its tolerance blurs nothing a
    // residual reads (kExactSpeciesUlps). Used where a declined crossing is
    // asked whether its flow carries it across (crossing_step_error); the
    // restart test's band, which decides slides, keeps every species'
    // tolerance. Empty where not read.
    std::vector<char> rate_constant;
    // Issue #1623: those of them none of whose rates reads a species. A rate a
    // state switch turns between two constants reads the same at probes on
    // one side of the switch, and is no clock: S, pushed at 4.19 below a
    // threshold on a counter clock and back above it, read as a counter of
    // its own. Used where the window screen asks whether a dip clears the bar
    // and which residuals read a clock, where the rest test asks whether the
    // state is within the bar of a surface, and where a slide's axis is
    // chosen.
    std::vector<char> exact_species;
    // How many times CVODE has been restarted inside this simulator
    // (reinit_cvode), for a reading kept across returns to tell whether the
    // trajectory it was read on is still the run's.
    long reinits = 0;
    void note_state(const double *x, int ns) {
        if (run_x_max.size() != static_cast<std::size_t>(ns)) {
            run_x_max.assign(static_cast<std::size_t>(ns), 0.0);
        }
        for (int i = 0; i < ns; ++i) {
            const double a = std::fabs(x[i]);
            if (a > run_x_max[static_cast<std::size_t>(i)]) {
                run_x_max[static_cast<std::size_t>(i)] = a;
            }
        }
    }
    // How many times each event has fired in the run so far, and all of them
    // together, counted where the run finds a trigger rising: the same count
    // in a run at other tolerances names the same fire. The batch being fired
    // is the one these were last moved for.
    std::vector<long> event_fire_counts;
    long event_fires_total = 0;
    std::vector<std::pair<int, long>> batch_occurrences;
    long batch_fires_before = 0;
    // The event fires and the state crossings of the run so far, the latest
    // of each last: one is asked about against every one of the other within
    // its reach, not the last alone, so that a fire or a crossing that comes
    // between two does not hide the first.
    struct EventFire {
        double t = 0.0;
        std::vector<int> reads;       // the species the triggers that fired read
        bool moves = false;           // whether a requested column moves that fire
        std::vector<double> x_before; // the state the event fired on
        // How far from t its fire time may be off, as a window to confirm
        // an order in (issue #1025). 0 for a trigger on the clock alone.
        double window = 0.0;
        // Which fire of which event this was, and how many fires came before.
        std::vector<std::pair<int, long>> occurrences;
        long fires_before = 0;
        // How far each column moves that fire, and the event named for it:
        // the one that moves, or the first that fired (issue #1277).
        std::vector<double> tau;
        int event = -1;
    };
    std::vector<EventFire> event_fires;
    struct StateCrossing {
        double t = 0.0;
        double reach = 0.0; // how far from t its crossing time is known
        // How far it may be off where the error the run has added up is
        // counted: a pair inside this and outside the reach is confirmed
        // against a tighter run rather than taken or refused (issue #1025).
        double window = 0.0;
        int residual_expr_idx = -1;
        double approach = 0.0; // the residual's flow as the state came to it
        // What the tighter run is allowed in the residual: its own
        // tolerances over the largest the species have been.
        double tight_floor = 0.0;
        std::string residual;
        std::vector<int> reads; // the species its residuals read
        bool moves = false;     // whether a requested column moves its crossing
        // Whether the right-hand side read as continuous across it, and what
        // it takes to read it again in another state: the species it reads,
        // where they were, the flow they crossed with, and the probe's step.
        bool continuous = false;
        std::vector<int> own;
        std::vector<double> x_own;
        std::vector<double> f_own;
        double step = 0.0;
        bool mapped = false;   // whether the reactions that read it are known
        std::vector<int> rxns; // and which they are
    };
    std::vector<StateCrossing> state_crossings;
    // A fire as a crossing later in the run asks about it in the window
    // (issue #1025): the residual of every state switch, in the order of
    // state_switch_all, where the state was when it fired. A fire whose
    // whole state has been dropped is still asked this way.
    struct FireMark {
        double t = 0.0;
        double window = 0.0;
        bool moves = false;
        std::vector<int> reads;
        int event = -1;
        long occurrence = 0;
        long fires_before = 0;
        std::vector<double> g;
        // The species the fire wrote, with their values before and after,
        // for whether a switch's jump changes with them.
        std::vector<int> written;
        std::vector<double> written_before;
        std::vector<double> written_after;
    };
    std::vector<FireMark> fire_marks;
    // No more than this many of each are kept: the fires with the state they
    // fired on, and the crossings and the fires' marks the window asks.
    // Where one that was dropped could still be within reach, or within the
    // window an order would be confirmed in, the run is refused: it cannot
    // be asked.
    static constexpr std::size_t kFiresKept = 64;
    static constexpr std::size_t kCrossingsKept = 4096;
    static constexpr std::size_t kMarksKept = 4096;
    double state_crossings_dropped_until = -std::numeric_limits<double>::infinity();
    // How far the window of a dropped crossing reaches, per switch residual,
    // and of a dropped fire, per event. A fire asks only the last crossing of
    // each switch, and a crossing only the last fire of each event, so one
    // dropped is missed only where none later of its switch or its event is
    // kept: with 4,216 crossings of one switch before an event, refusing on
    // any one dropped refused a run main returns right.
    std::vector<std::pair<int, double>> dropped_crossing_windows;
    std::vector<std::pair<int, double>> dropped_fire_windows;
    static void reach_until(std::vector<std::pair<int, double>> &dropped, int key, double until) {
        for (auto &one : dropped) {
            if (one.first == key) {
                one.second = std::max(one.second, until);
                return;
            }
        }
        dropped.emplace_back(key, until);
    }

    // ── Confirming an order against a tighter run (issue #1025) ───────────
    // A fire, or a clock's switch, and a state crossing outside the reach of
    // each other but inside the window, are not refused or taken on an
    // estimate. Both directions of one failed: summed over every step, the
    // estimate refused a run main returns right (a switch 0.7 from an event
    // after 10⁴ steps); read off |x| at the crossing, it let one through
    // whose error was made where |x| was 10⁶ times larger. Each such pair is
    // kept, and after the run a plain run at a hundredth of the tolerances,
    // from the same start, says which side of the switch's surface the
    // state was on when the other happened. The pair stands where both runs
    // put it on one side and the residual there is more than twice what it
    // moved between the two runs. Anything else, a run that cannot be
    // matched, or a tighter run that fails, is refused.
    struct OrderToConfirm {
        bool at_fire = true; // a fire, or a clock's switch at t_other
        int event = -1;      // the fire's event and its count, at a fire
        long occurrence = 0;
        long fires_before = 0; // fires before that one in the run
        double t_other = 0.0;  // when the fire or the clock's switch was
        double t_crossing = 0.0;
        // Whether the switch crossed in this run, or was on its way to its
        // surface at t_other and was not asked of a crossing.
        bool crossed = true;
        int residual_expr_idx = -1;
        std::string residual;
        double g_loose = 0.0; // the residual there in this run
        double tight_floor = 0.0;
        int issue = 945;
        // A clock's switch: which instant, whose state in this run is read
        // where the run stopped there. Where it did not, `g_loose` is the
        // residual taken along the rate it came to its surface at.
        long clock_idx = -1;
    };
    std::vector<OrderToConfirm> orders_to_confirm;
    // Keeps a pair to confirm, or refuses where there are too many.
    void keep_order_to_confirm(const OrderToConfirm &order);
    // No more pairs than this are confirmed; past it the run is refused.
    static constexpr std::size_t kOrdersKept = 16384;
    // What the tighter run reads for those pairs: the state each asked-for
    // fire was on, and the state at each asked-for time. Set on the tighter
    // run's Impl alone.
    struct OrderProbe {
        struct AtFire {
            int event = -1;
            long occurrence = 0;
            bool found = false;
            double t = 0.0;
            long fires_before = 0;
            std::vector<double> x;
        };
        struct AtTime {
            double t = 0.0;
            bool found = false;
            std::vector<double> x;
        };
        std::vector<AtFire> fires;
        std::vector<AtTime> times;
    };
    OrderProbe *order_probe = nullptr;
    // Counts a batch of rising triggers at t, on the state `x_before` they
    // rose on, and hands it to the probe of a tighter run.
    void note_firing(const std::vector<int> &firing, double t, const double *x_before, int ns,
                     int n_events) {
        if (event_fire_counts.size() != static_cast<std::size_t>(n_events)) {
            event_fire_counts.assign(static_cast<std::size_t>(n_events), 0);
        }
        batch_occurrences.clear();
        batch_fires_before = event_fires_total;
        for (int ei : firing) {
            if (ei < 0 || ei >= n_events) {
                continue;
            }
            const long occurrence = event_fire_counts[static_cast<std::size_t>(ei)]++;
            batch_occurrences.emplace_back(ei, occurrence);
            if (order_probe != nullptr) {
                for (OrderProbe::AtFire &want : order_probe->fires) {
                    if (!want.found && want.event == ei && want.occurrence == occurrence) {
                        want.found = true;
                        want.t = t;
                        want.fires_before = batch_fires_before;
                        want.x.assign(x_before, x_before + ns);
                    }
                }
            }
        }
        event_fires_total += static_cast<long>(firing.size());
    }
    // Reads the state at an asked-for time into the probe of a tighter run.
    void note_time(double t, const double *x, int ns) {
        if (order_probe == nullptr) {
            return;
        }
        for (OrderProbe::AtTime &want : order_probe->times) {
            if (!want.found && want.t == t) {
                want.found = true;
                want.x.assign(x, x + ns);
            }
        }
    }
    // The state at each clock's switch the run has stopped at, for a pair
    // in the window that asks this run's residual there (issue #1025).
    std::vector<std::pair<std::size_t, std::vector<double>>> clock_states;
    void note_clock_state(double t, const double *x, int ns) {
        if (state_switch_all.empty() || clock_instants.empty() ||
            clock_states.size() >= kMarksKept) {
            return;
        }
        // Not `near`: <windef.h> defines it away, and MSVC read `const double = ...`.
        const double slack = 4.0 * kSwitchInstantUlps * std::numeric_limits<double>::epsilon() *
                             std::max(std::fabs(t), 1.0);
        const auto at = std::lower_bound(clock_instants.begin(), clock_instants.end(), t - slack);
        if (at == clock_instants.end() || !(*at <= t + slack)) {
            return;
        }
        const auto idx = static_cast<std::size_t>(at - clock_instants.begin());
        for (const auto &one : clock_states) {
            if (one.first == idx) {
                return;
            }
        }
        clock_states.emplace_back(idx, std::vector<double>(x, x + ns));
    }
    const std::vector<double> *clock_state(long idx) const {
        for (const auto &one : clock_states) {
            if (static_cast<long>(one.first) == idx) {
                return &one.second;
            }
        }
        return nullptr;
    }
    // The g a residual reads at (t, x). Leaves the model synced there.
    double residual_at(int gidx, double t, const std::vector<double> &x, int ns) {
        sync_model_at(t, x.data(), ns);
        return model.evaluator().evaluate(gidx);
    }
    // Whether the right-hand side jumps across a state switch's surface in
    // the state `rest` at `t_at`: its own species are put a step either side
    // of where they crossed, along the flow they crossed with. A change that
    // does not halve with the step is a jump. Leaves the model at the last
    // state it read.
    bool jumps_across_surface(const std::vector<int> &own, const std::vector<double> &x_own,
                              const std::vector<double> &f_own, double step,
                              std::vector<double> rest, double t_at, const std::vector<int> *rxns);
    // Whether what happens between `before` at t_before and `after` at
    // t_after changes the jump the right-hand side makes across a switch's
    // surface, read with its own species put a step either side of where
    // they crossed. Where it does not, the switch and what happens commute:
    // a law that one does not read, `piecewise(k, B > 1e-9, 0)` beside
    // `piecewise(r, time >= tau, 0)`, has no kink in their order, and a pair
    // in the window is not confirmed (issue #1025). Leaves the model at the
    // last state it read.
    bool changes_the_jump(const std::vector<int> &own, const std::vector<double> &x_own,
                          const std::vector<double> &f_own, double step, std::vector<double> before,
                          double t_before, std::vector<double> after, double t_after,
                          const std::vector<int> *rxns);
    // Whether a change in the right-hand side between two points is a jump.
    // Species by species: `once` is the change at one step and `twice` at
    // two, and a jump is a change above `above` that does not halve with the
    // step. What is read is the flux of the reactions whose rate law reads
    // the switch, where they are known, and `above` is kHiddenJumpRelTol of
    // that flux at the two points and the rounding of its gross. Read
    // against a millionth of the largest net rate in the model, or of the
    // rate of the species the switch reads, or of the species' whole rate,
    // a jump of 0.5 was hidden by a bystander, by the switch's species, or
    // by another source of its own species, made at 1e6. Read against
    // nothing but rounding, two branches that meet to the nine digits their
    // constants are written to, `0.333333333*X` and 0.5 at X = 1.5, were a
    // jump.
    static constexpr double kHiddenJumpRelTol = 1e-8;
    static bool some_species_jumps(const std::vector<double> &once,
                                   const std::vector<double> &above,
                                   const std::vector<double> &twice) {
        for (std::size_t u = 0; u < once.size(); ++u) {
            if (once[u] > above[u] && once[u] > 0.75 * twice[u]) {
                return true;
            }
        }
        return false;
    }
    // Refuses where something that happens at t_evt, `what`, finds a
    // state-dependent switch on its surface or within what the tolerances
    // allow of it, and the right-hand side jumps there unseen. `before` and
    // `after` are the state either side of what happens, with the flow in
    // each. Given `window_order`, which names what happens to a tighter run,
    // a switch on its way to its surface past one step's tolerances and
    // within the window is kept to confirm (issue #1025): it may have
    // crossed first, and no crossing of it is in this run to ask.
    void refuse_a_switch_on_its_surface_here(
        double t_evt, int ns, const std::vector<double> &before,
        const std::vector<double> &f_before, double t_before, const std::vector<double> &after,
        const std::vector<double> &f_after, double t_after, const std::vector<int> &reads,
        const std::string &what, int issue, const OrderToConfirm *window_order = nullptr);
    // The CVODE memory of the run under way, for the steps it has taken.
    void *run_cvode_mem = nullptr;
    // What a crossing reads beside species: the time itself. `S + time >= thr`
    // reads S alone among the species and crosses where the time says.
    static constexpr int kReadsTime = -1;
    // Whether two crossings are on one trajectory: each reads one species, and
    // it is the same one. The root finder takes those in the order they come
    // in, `A < thr1` and `A < thr2` a few hundred ulp apart. Any other two are
    // each known to the tolerances of the run, and their order is not:
    // `V > U·e³` and `V >= 6` both read V, and cross where U says.
    static bool one_trajectory(const std::vector<int> &a, const std::vector<int> &b) {
        if (a.empty() || b.empty()) {
            return false;
        }
        const int species = a.front();
        auto only = [species](const std::vector<int> &reads) {
            return std::all_of(reads.begin(), reads.end(),
                               [species](int j) { return j == species; });
        };
        return only(a) && only(b);
    }

    // Issue #897: whether a plain run should restart at state switch `sw`'s
    // root, located at (t, x) in a step that ended at t_end. True when the
    // solver's trajectory over the rest of the step goes beyond the surface by
    // more than the tolerance can blur, and the flow on the near side stays
    // finite as the
    // surface is approached and carries the residual across it in the
    // direction `dir` (+1 rising, -1 falling) the root finder reported; true
    // also when no near-side point can be built. Leaves the model synced at
    // (t, x). `reads_time` is NetworkModel::state_switch_reads_time for `sw`.
    // Where given, `resolved` is set to whether the crossing cleared the band,
    // and `grad` to dg/dx at (t, x) over the residual's species (issue #908).
    bool flow_carries_state_switch(void *cvode_mem, double t, const double *x, int ns,
                                   const NetworkModel::StateSwitch &sw, int dir, double t_end,
                                   N_Vector scratch, double rtol, double atol,
                                   const std::vector<double> &atol_v, const AtolTracking &tracking,
                                   bool reads_time, bool *resolved = nullptr,
                                   std::vector<double> *grad_out = nullptr);
    // How far, in tolerance units of the species it is worst in, a step that
    // crossed switch `sw` at (t, x) carried the far side's rate over `span`
    // before it: in each species, the slope CVODE's interpolant has there
    // (`slope`) less the rate on the near side, no more than the jump in rate
    // across the surface (far side less near side, each read a few doubles of
    // the residual from it along the coordinate that moves it most), times
    // span, in CVODE's error weights. A step whose end has come back to the
    // near side's rate (a window opened and closed in it) carries none; a
    // species that does not jump carries none. NaN where either side cannot
    // be read. `dir` is the side the crossing goes to, as a root's is.
    //
    // Where given, `genuine` is set to whether the crossing's flows are a
    // crossing's: on the near side dg/dt is the same, to a quarter, at the
    // distance read and twice it, and carries the residual across (as the
    // restart test asks, flow_carries_state_switch); and on the far side it
    // carries it on, away from the surface. Not a slide, whose far side sends
    // it back; nor a state parked beside the surface or a residual on an
    // unstable one, whose near-side flow falls with the distance; nor a
    // graze, whose flow there falls as its root.
    //
    // Where `x_end` and `slope_end` are given, the step's end, `span_after`
    // past the crossing, is read as well (issue #1623): in each species, the
    // slope CVODE's polynomial has there less the rate at the state it has
    // there, no more than the jump, times span_after. A crossing the restart
    // test declines is stepped on from that polynomial, and where the step
    // that crossed still carries the near side's rate at its end, the steps
    // after it carry it on.
    double crossing_step_error(void *cvode_mem, double t, const double *x, const double *slope,
                               int ns, const NetworkModel::StateSwitch &sw, int dir, double span,
                               N_Vector scratch, bool *genuine = nullptr,
                               double genuine_above = 0.0, double *blur = nullptr,
                               const double *x_end = nullptr, const double *slope_end = nullptr,
                               double span_after = 0.0);
    // Forget the order probe's states asked for at `t` or later, read again
    // where the run re-takes a stretch.
    void forget_times_from(double t) {
        if (order_probe == nullptr) {
            return;
        }
        for (OrderProbe::AtTime &want : order_probe->times) {
            if (want.t >= t) {
                want.found = false;
            }
        }
    }
};

// ─── Observable output sensitivities (GH #197) ───────────────────────────────
//
// BNGL observables are linear in species: obs_j = Σ_i c_ji·x_i, where c_ji
// folds the GroupEntry factor and — for an amount-valued species — the
// volume scaling that update_observables() applies (model.cpp:1142). So
// d obs_j/dθ = Σ_i c_ji·dx_i/dθ: a runtime chain rule over the CVODES
// species sensitivities extracted in run(), no codegen required. The same
// coefficients drive both the parameter axis and the IC axis; only the
// source dx/dθ vector differs (yS parameter cols vs IC cols). Expression
// (global-function) sensitivities are nonlinear and are left to the codegen
// stage (#198) — those blocks stay empty here.
// Issue #170 stage 3: `weight` is not constant in every parameter. When the
// amount conversion above reads a *writable* compartment size, the coefficient
// itself is that parameter, so d obs_j/dV carries a direct Σ factor_ji·x_i on
// top of the chain rule — the observable's own units move with the volume. That
// term is the whole answer at t=0, where every dx_i/dθ is still zero.
struct ObsSensTerm {
    int obs;           // observable row (0-based, recording order)
    int species0;      // 0-based species index it reads
    double weight;     // c_ji = factor · (amount_valued ? volume_factor : 1)
    int vol_param;     // (#170) the parameter `weight`'s conversion IS, or -1
    double raw_factor; // ∂c_ji/∂V = factor, meaningful when vol_param >= 0
};

// Issue #545: how closely a state-switch dt*/dθ — a finite difference — has to
// match an emitted comoving shift for its column to enter that frame. The shift
// itself is exact; this only decides which case the crossing is.
inline constexpr double kComovingStateSwitchRelTol = 1e-5;

// ─── Output sensitivities of a row (GH #197, GH #198) ────────────────────────
//
// What run() records beside each row's species columns, and the held engine's
// sensitivity run (issue #2052) with it, by this one code.
//
// Observables (GH #197): d obs_j/dθ = Σ_i c_ji·dx_i/dθ, a runtime chain rule
// over the species columns, no codegen required. The c_ji coefficient table is
// built once by build_observable_sens_terms (which carries the derivation);
// the same table drives both the parameter axis and the IC axis, only the
// source dx/dθ vector differs.
//
// Expressions (GH #198): global functions are nonlinear in species,
// observables and parameters, so d func_m/dθ needs the full chain rule over the
// expression graph, emitted as compiled C (bngsim_codegen_output_sens) in the
// same .so as the RHS, so value and derivative never diverge. The compiled
// evaluator recomputes obs[]/func[] from the current state and folds the
// per-column state sensitivities into func_sens_out[c*N_FUNC + m]; the
// parameter term is the Kronecker δ plus the derived-parameter chain
// (sens.plist[c] selects the differentiated parameter; IC columns carry the
// params.size() sentinel and skip it). Unsupported functions are written NaN
// by the codegen and rejected by the Result at selection time (never silently
// wrong). A null symbol (codegen inactive or a declined model) leaves the
// blocks empty — an expression: selector then raises rather than reading
// zeros.
//
// A row's columns are handed as sens_ptrs[0..n_p) for the parameter axis and
// sens_ptrs[n_p..n_total) for the IC axis, the order CVodeGetSens fills.
class OutputSensitivities {
  public:
    OutputSensitivities(const NetworkModel &model, Result &result, CvodeUserData &user_data,
                        const SensitivityState &sens, int n_out)
        : result_(result), user_data_(user_data), plist_(sens.plist), n_obs_(model.n_observables()),
          n_func_(model.n_functions()), n_p_(sens.n_p), n_ic_(sens.n_ic), n_sens_(sens.n_total) {
        obs_p_ = n_p_ > 0 && n_obs_ > 0;
        obs_ic_ = n_ic_ > 0 && n_obs_ > 0;
        if (obs_p_ || obs_ic_) {
            terms_ = build_observable_sens_terms(model);
            for (const auto &term : terms_) {
                if (term.vol_param >= 0) {
                    has_volume_ = true;
                    break;
                }
            }
        }
        // Scratch outputs laid out [col][obs] so the pointer arrays hand
        // record_observable_sensitivities* the sens_data[c][j] view it expects.
        if (obs_p_) {
            result_.allocate_observable_sensitivities(n_out, n_obs_, n_p_);
            obs_p_buf_.assign(static_cast<size_t>(n_p_) * n_obs_, 0.0);
            obs_p_ptrs_.resize(n_p_);
            for (int p = 0; p < n_p_; ++p) {
                obs_p_ptrs_[p] = obs_p_buf_.data() + static_cast<size_t>(p) * n_obs_;
            }
        }
        if (obs_ic_) {
            result_.allocate_observable_sensitivities_ic(n_out, n_obs_, n_ic_);
            obs_ic_buf_.assign(static_cast<size_t>(n_ic_) * n_obs_, 0.0);
            obs_ic_ptrs_.resize(n_ic_);
            for (int k = 0; k < n_ic_; ++k) {
                obs_ic_ptrs_[k] = obs_ic_buf_.data() + static_cast<size_t>(k) * n_obs_;
            }
        }
        expr_ = user_data_.codegen_output_sens_fn != nullptr && n_func_ > 0 && n_sens_ > 0;
        expr_p_ = expr_ && n_p_ > 0;
        expr_ic_ = expr_ && n_ic_ > 0;
        if (expr_p_) {
            result_.allocate_expression_sensitivities(n_out, n_func_, n_p_);
        }
        if (expr_ic_) {
            result_.allocate_expression_sensitivities_ic(n_out, n_func_, n_ic_);
        }
        if (expr_) {
            func_buf_.assign(static_cast<size_t>(n_sens_) * n_func_, 0.0);
            func_ptrs_.resize(n_sens_);
            for (int c = 0; c < n_sens_; ++c) {
                func_ptrs_[c] = func_buf_.data() + static_cast<size_t>(c) * n_func_;
            }
        }
    }

    // The observables' at row `time_index`, whose species are `y`.
    void record_observables(int time_index, const double *y, const double *const *sens_ptrs) {
        if (obs_p_) {
            std::fill(obs_p_buf_.begin(), obs_p_buf_.end(), 0.0);
            for (int p = 0; p < n_p_; ++p) {
                const double *ys = sens_ptrs[p];
                double *out = obs_p_buf_.data() + static_cast<size_t>(p) * n_obs_;
                // (#170 stage 3) The differentiated parameter, so a column that
                // IS a compartment size can pick up the direct ∂c_ji/∂V term
                // below. `has_volume_` is false for every model without an
                // amount-valued species on a writable size, which is all of
                // .net and every hOSU=false SBML model — the branch is then
                // hoisted out of the inner loop entirely.
                const int p_idx = plist_[p];
                for (const auto &term : terms_) {
                    out[term.obs] += term.weight * ys[term.species0];
                    if (has_volume_ && term.vol_param == p_idx) {
                        out[term.obs] += term.raw_factor * y[term.species0];
                    }
                }
            }
            result_.record_observable_sensitivities(time_index, obs_p_ptrs_.data(), n_obs_, n_p_);
        }
        if (obs_ic_) {
            std::fill(obs_ic_buf_.begin(), obs_ic_buf_.end(), 0.0);
            const double *const *ic_ptrs = sens_ptrs + n_p_;
            for (int k = 0; k < n_ic_; ++k) {
                const double *ys = ic_ptrs[k];
                double *out = obs_ic_buf_.data() + static_cast<size_t>(k) * n_obs_;
                for (const auto &term : terms_) {
                    out[term.obs] += term.weight * ys[term.species0];
                }
            }
            result_.record_observable_sensitivities_ic(time_index, obs_ic_ptrs_.data(), n_obs_,
                                                       n_ic_);
        }
    }

    // The expressions' at row `time_index`, at (t_row, y).
    void record_expressions(int time_index, double t_row, const double *y,
                            const double *const *sens_ptrs) {
        if (!expr_) {
            return;
        }
        std::fill(func_buf_.begin(), func_buf_.end(), 0.0);
        user_data_.codegen_output_sens_fn(
            t_row, y, user_data_.codegen_so_data.param_values, sens_ptrs, plist_.data(), n_sens_,
            /*obs_sens_out=*/nullptr, func_buf_.data(), &user_data_.codegen_so_data);
        if (expr_p_) {
            result_.record_expression_sensitivities(time_index, func_ptrs_.data(), n_func_, n_p_);
        }
        if (expr_ic_) {
            result_.record_expression_sensitivities_ic(time_index, func_ptrs_.data() + n_p_,
                                                       n_func_, n_ic_);
        }
    }

  private:
    Result &result_;
    CvodeUserData &user_data_;
    const std::vector<int> &plist_;
    int n_obs_;
    int n_func_;
    int n_p_;
    int n_ic_;
    int n_sens_;
    bool obs_p_ = false;
    bool obs_ic_ = false;
    bool has_volume_ = false;
    bool expr_ = false;
    bool expr_p_ = false;
    bool expr_ic_ = false;
    std::vector<ObsSensTerm> terms_;
    std::vector<double> obs_p_buf_;
    std::vector<double> obs_ic_buf_;
    std::vector<const double *> obs_p_ptrs_;
    std::vector<const double *> obs_ic_ptrs_;
    std::vector<double> func_buf_;
    std::vector<const double *> func_ptrs_;
};

} // namespace bngsim
