// bngsim/tests/test_crossing_record.cpp: the crossing record's functions, on records written
// by hand (docs/development/integrator-contract.md: the crossing record, G5, G7's step 6,
// G8's entry and G9; docs/development/sensitivity-terms.md §3 to §5).
//
// Each record is built from a model whose solution is known in closed form, or whose crossing
// time is solved to the double where it has none. Each expected column is the derivative of
// that solution just past the crossing: written out where it is short, and otherwise a
// central difference of the closed form, extrapolated. Nothing here reads the discontinuity
// suite's references (parity_checks/discontinuity), so the suite stays a second opinion.
//
// Some tests count exact roundings (the pins of kTermEps, a flow kept to the bit), so the
// file must be built without floating-point contraction, as the root CMakeLists.txt builds
// everything (-ffp-contract=off). main() refuses to run otherwise.

#include "crossing_record.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cr = bngsim::crossing;
using Vec = std::vector<double>;
using Flags = std::vector<std::uint8_t>;

static int tests_run = 0;
static int tests_passed = 0;
static const double kEps = std::numeric_limits<double>::epsilon();
static const double kNaN = std::numeric_limits<double>::quiet_NaN();

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cout << "    CHECK failed: " #cond " (line " << __LINE__ << ")\n";                \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#define CHECK_COLUMNS(got, want, rtol)                                                             \
    do {                                                                                           \
        if (!columns_near((got), (want), (rtol))) {                                                \
            std::cout << "    CHECK_COLUMNS failed: " #got " against " #want " (line " << __LINE__ \
                      << ")\n";                                                                    \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#define CHECK_REFUSED(expr)                                                                        \
    do {                                                                                           \
        bool _threw = false;                                                                       \
        try {                                                                                      \
            (void)(expr);                                                                          \
        } catch (const std::invalid_argument &) {                                                  \
            _threw = true;                                                                         \
        }                                                                                          \
        if (!_threw) {                                                                             \
            std::cout << "    CHECK_REFUSED failed: " #expr " (line " << __LINE__ << ")\n";        \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#define RUN_TEST(func)                                                                             \
    do {                                                                                           \
        ++tests_run;                                                                               \
        std::cout << "  " << #func << "... " << std::flush;                                        \
        int _rc = 1;                                                                               \
        try {                                                                                      \
            _rc = func();                                                                          \
        } catch (const std::exception &e) {                                                        \
            std::cout << "threw: " << e.what() << " ";                                             \
        }                                                                                          \
        if (_rc == 0) {                                                                            \
            ++tests_passed;                                                                        \
            std::cout << "OK" << std::endl;                                                        \
        } else {                                                                                   \
            std::cout << "FAILED" << std::endl;                                                    \
        }                                                                                          \
    } while (0)

// Entry by entry within rtol of the larger of 1 and the largest entry of want's column, for
// column-major blocks with `rows` rows. NaN matches only NaN.
static bool columns_near(const Vec &got, const Vec &want, double rtol, std::size_t rows = 0) {
    if (got.size() != want.size()) {
        std::cout << "    sizes " << got.size() << " and " << want.size() << "\n";
        return false;
    }
    if (rows == 0) {
        rows = want.size();
    }
    for (std::size_t base = 0; base < want.size(); base += rows) {
        double scale = 1.0;
        for (std::size_t i = base; i < base + rows && i < want.size(); ++i) {
            if (std::isfinite(want[i])) {
                scale = std::max(scale, std::fabs(want[i]));
            }
        }
        for (std::size_t i = base; i < base + rows && i < want.size(); ++i) {
            const bool both_nan = std::isnan(got[i]) && std::isnan(want[i]);
            if (!both_nan && !(std::fabs(got[i] - want[i]) <= rtol * scale)) {
                std::cout.precision(17);
                std::cout << "    entry " << i << ": got " << got[i] << ", want " << want[i]
                          << "\n";
                return false;
            }
        }
    }
    return true;
}

// ∂F/∂p, column-major (F's size by p's size): central differences at h and h/2, h = 1e-3 of
// max(|p_j|, 1), extrapolated as (4·D(h/2) − D(h))/3. Its error is about h⁴ times F's fifth
// derivative plus F's rounding over h, near 1e-12 for the closed forms here.
static Vec derivative(const std::function<Vec(const Vec &)> &F, const Vec &p) {
    const std::size_t m = F(p).size();
    Vec out(m * p.size());
    for (std::size_t j = 0; j < p.size(); ++j) {
        auto central = [&](double h) {
            Vec up = p;
            Vec dn = p;
            up[j] += h;
            dn[j] -= h;
            const double realized = up[j] - dn[j];
            const Vec a = F(up);
            const Vec b = F(dn);
            Vec d(m);
            for (std::size_t i = 0; i < m; ++i) {
                d[i] = (a[i] - b[i]) / realized;
            }
            return d;
        };
        const double h = 1e-3 * std::max(std::fabs(p[j]), 1.0);
        const Vec d1 = central(h);
        const Vec d2 = central(h / 2);
        for (std::size_t i = 0; i < m; ++i) {
            out[j * m + i] = (4.0 * d2[i] - d1[i]) / 3.0;
        }
    }
    return out;
}

// The root of phi in [lo, hi], where phi changes sign, to adjacent doubles.
static double root(const std::function<double(double)> &phi, double lo, double hi) {
    double flo = phi(lo);
    for (int it = 0; it < 2000; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (mid <= lo || mid >= hi) {
            break;
        }
        const double fm = phi(mid);
        if ((fm < 0) == (flo < 0)) {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    return std::fabs(phi(lo)) <= std::fabs(phi(hi)) ? lo : hi;
}

// Gauss-Legendre with 5 points on [a, b] (b may be below a).
static double integrate(const std::function<double(double)> &f, double a, double b) {
    static const double x[5] = {0.0, 0.5384693101056831, -0.5384693101056831, 0.9061798459386640,
                                -0.9061798459386640};
    static const double w[5] = {0.5688888888888889, 0.4786286704993665, 0.4786286704993665,
                                0.2369268850561891, 0.2369268850561891};
    const double mid = 0.5 * (a + b);
    const double half = 0.5 * (b - a);
    double s = 0.0;
    for (int i = 0; i < 5; ++i) {
        s += w[i] * f(mid + half * x[i]);
    }
    return s * half;
}

static cr::Record state_jump(std::size_t n, std::size_t np) {
    cr::Record r;
    r.reads = cr::Reads::State;
    r.effect = cr::Effect::Jump;
    r.n = n;
    r.np = np;
    r.b_before = {0};
    r.b_after = {1};
    return r;
}

// ── A: X' = k1 below c and k2 above ─────────────────────────────────────────────────────────
//
// X(0) = x0, p = (k1, k2, c, x0). t* = (c − x0)/k1, so τ = (−t*/k1, 0, 1/k1, −1/k1). Past it
// X = c + k2·(t − t*), so s⁺ = (k2·t*/k1, 0, 1 − k2/k1, k2/k1). At (2, 1/2, 3, 1) every
// number is exact. With k2 < 0 the after flow points back and X stays at c: s⁺ = (0, 0, 1, 0).

static cr::Record record_a(double k2) {
    const double k1 = 2.0;
    const double c = 3.0;
    const double x0 = 1.0;
    const double t = (c - x0) / k1;
    cr::Record r = state_jump(1, 4);
    r.t_star = t;
    r.x_before = r.x_after = {c};
    r.f_before = {k1};
    r.f_after = {k2};
    r.g_x = {1.0};
    r.g_p = {0.0, 0.0, -1.0, 0.0};
    r.s_before = {t, 0.0, 0.0, 1.0};
    return cr::complete(r);
}

static int test_tau_of_a_state_switch_is_the_implicit_function_formula() {
    const cr::Record r = record_a(0.5);
    CHECK(r.tau == Vec({-0.5, 0.0, 0.5, -0.5}));
    CHECK(r.moves == Flags({1, 0, 1, 1}));
    CHECK(r.gdot_before.value == 2.0 && r.gdot_after.value == 0.5);
    CHECK(cr::kind(r) == cr::Kind::Transversal);
    return 0;
}

static int test_a_jump_is_the_columns_of_the_solution_past_it() {
    const cr::Columns c = cr::jump(record_a(0.5));
    CHECK(c.s == Vec({0.25, 0.0, 0.75, 0.25}));
    for (cr::Refusal f : c.refused) {
        CHECK(f == cr::Refusal::None);
    }
    return 0;
}

// ── B: X1' = −a·X1, and X2' = b while X1 > c, d once it falls below ────────────────────────
//
// p = (a, X0, c, b, d), X1(0) = X0, X2(0) = 0, so t* = ln(X0/c)/a. Past it X2 = b·t* +
// d·(t − t*), so s⁺(X2) = (b − d)·τ + t*·[p = b], and X1's columns do not jump.

static Vec b_params() { return {0.5, 4.0, 1.0, 2.0, 0.25}; }
static double b_tstar(const Vec &p) { return std::log(p[1] / p[2]) / p[0]; }
static Vec b_before(double t, const Vec &p) { return {p[1] * std::exp(-p[0] * t), p[3] * t}; }

static cr::Record record_b() {
    const Vec p = b_params();
    const double t = b_tstar(p);
    const double a = p[0], X0 = p[1], b = p[3], d = p[4];
    cr::Record r = state_jump(2, 5);
    r.t_star = t;
    r.x_before = r.x_after = b_before(t, p);
    const double x1 = r.x_before[0];
    r.f_before = {-a * x1, b};
    r.f_after = {-a * x1, d};
    r.g_x = {-1.0, 0.0}; // g = c − X1, below 0 before
    r.g_p = {0.0, 0.0, 1.0, 0.0, 0.0};
    r.s_before = {-t * x1, 0.0,  // a
                  x1 / X0, 0.0,  // X0
                  0.0,     0.0,  // c
                  0.0,     t,    // b
                  0.0,     0.0}; // d
    return cr::complete(r);
}

static int test_a_jump_on_one_species_of_two_matches_the_closed_form() {
    const Vec p = b_params();
    const double t = b_tstar(p);
    const double a = p[0], X0 = p[1], c = p[2], b = p[3], d = p[4];
    const cr::Record r = record_b();
    const Vec tau = {-t / a, 1.0 / (a * X0), -1.0 / (a * c), 0.0, 0.0};
    CHECK_COLUMNS(r.tau, tau, 4 * kEps);
    const cr::Columns col = cr::jump(r);
    Vec want = r.s_before;
    for (std::size_t j = 0; j < 5; ++j) {
        want[j * 2 + 1] += (b - d) * tau[j];
    }
    CHECK_COLUMNS(col.s, want, 8 * kEps);
    // And against the solution itself: X past t*, as a function of p, at t*'s own value.
    const auto after = [t](const Vec &q) {
        const double ts = b_tstar(q);
        return Vec{q[1] * std::exp(-q[0] * t), q[3] * ts + q[4] * (t - ts)};
    };
    CHECK(columns_near(col.s, derivative(after, p), 1e-9, 2));
    return 0;
}

// The columns at a later time, by differences of the solution as it runs past the crossing,
// are the jump carried on by the after branch: X2' = d, so s(X2) grows by (t1 − t*)·[p = d].
static int test_the_jump_carries_on_to_the_differences_of_the_run_past_it() {
    const Vec p = b_params();
    const double t = b_tstar(p);
    const double t1 = t + 0.75;
    const cr::Columns col = cr::jump(record_b());
    const auto run = [t1](const Vec &q) {
        const double ts = b_tstar(q); // t1 is past every nearby crossing
        return Vec{q[1] * std::exp(-q[0] * t1), q[3] * ts + q[4] * (t1 - ts)};
    };
    const Vec fd = derivative(run, p);
    Vec want = col.s;
    for (std::size_t j = 0; j < 5; ++j) {
        want[j * 2] = p[1] * std::exp(-p[0] * t1) * (j == 0 ? -t1 : 0.0) +
                      std::exp(-p[0] * t1) * (j == 1 ? 1.0 : 0.0);
    }
    want[4 * 2 + 1] += t1 - t;
    CHECK(columns_near(fd, want, 1e-9, 2));
    return 0;
}

// ── C: a threshold that moves with time, both species' flows jumping, t* with no closed form ─
//
// X1' = b − a·X1 + u·[X1 < θ], θ = c0 + v·t, and X2' = kon while X1 >= θ, koff after.
// p = (a, b, u, X0, c0, v, kon, koff). X1 falls from X0 and θ rises, so they meet once; t*
// is solved to the double, and the columns past it are differences of the after branch's
// solution, X1 = e + (θ(t*) − e)·exp(−a·(t − t*)) with e = (b + u)/a.

static Vec c_params() { return {0.7, 0.5, -0.4, 3.0, 1.0, 0.2, 2.0, 0.3}; }
static double c_x1(double t, const Vec &p) {
    return p[1] / p[0] + (p[3] - p[1] / p[0]) * std::exp(-p[0] * t);
}
static double c_theta(double t, const Vec &p) { return p[4] + p[5] * t; }
static double c_tstar(const Vec &p) {
    return root([&](double t) { return c_x1(t, p) - c_theta(t, p); }, 0.0, 50.0);
}
static Vec c_after(double t, const Vec &p) {
    const double ts = c_tstar(p);
    const double e = (p[1] + p[2]) / p[0];
    return {e + (c_theta(ts, p) - e) * std::exp(-p[0] * (t - ts)), p[6] * ts + p[7] * (t - ts)};
}

static cr::Record record_c() {
    const Vec p = c_params();
    const double t = c_tstar(p);
    cr::Record r = state_jump(2, 8);
    r.t_star = t;
    r.x_before = r.x_after = {c_x1(t, p), p[6] * t};
    const double x1 = r.x_before[0];
    r.f_before = {p[1] - p[0] * x1, p[6]};
    r.f_after = {p[1] + p[2] - p[0] * x1, p[7]};
    r.g_x = {-1.0, 0.0}; // g = θ − X1
    r.g_t = p[5];
    r.g_p = {0.0, 0.0, 0.0, 0.0, 1.0, t, 0.0, 0.0};
    r.s_before = derivative([t](const Vec &q) { return Vec{c_x1(t, q), q[6] * t}; }, p);
    return cr::complete(r);
}

static int test_tau_on_a_moving_threshold_is_the_derivative_of_the_solved_crossing() {
    const cr::Record r = record_c();
    CHECK(cr::kind(r) == cr::Kind::Transversal);
    const Vec fd = derivative([](const Vec &q) { return Vec{c_tstar(q)}; }, c_params());
    CHECK(columns_near(r.tau, fd, 1e-9, 1));
    return 0;
}

static int test_a_jump_on_a_moving_threshold_matches_differences_of_the_solution() {
    const cr::Record r = record_c();
    const double t = r.t_star;
    const cr::Columns col = cr::jump(r);
    const Vec fd = derivative([t](const Vec &q) { return c_after(t, q); }, c_params());
    CHECK(columns_near(col.s, fd, 1e-8, 2));
    return 0;
}

// ── Scheduled crossings: τ = ∂T/∂p as given ─────────────────────────────────────────────────

// X' = k0 + d·[time() > 3c], p = (k0, d, c, X0) at (1/2, 2, 3/2, 1): t* = 9/2, ∂T/∂c = 3, and
// past it X = X0 + k0·t + d·(t − 3c), so s⁺ = (t*, 0, −3d, 1). Every number is exact.
static int test_a_time_switch_jumps_by_its_schedules_tau() {
    cr::Record r = state_jump(1, 4);
    r.reads = cr::Reads::Time;
    r.t_star = 4.5;
    r.x_before = r.x_after = {1.0 + 0.5 * 4.5};
    r.f_before = {0.5};
    r.f_after = {2.5};
    r.g_x = {0.0};
    r.g_t = 1.0;
    r.g_p = {0.0, 0.0, -3.0, 0.0};
    r.dT_dp = {0.0, 0.0, 3.0, 0.0};
    r.s_before = {4.5, 0.0, 0.0, 1.0};
    r = cr::complete(r);
    CHECK(r.tau == Vec({0.0, 0.0, 3.0, 0.0}));
    CHECK(r.moves == Flags({0, 0, 1, 0}));
    CHECK(cr::kind(r) == cr::Kind::Transversal);
    CHECK(cr::jump(r).s == Vec({4.5, 0.0, -6.0, 1.0}));
    return 0;
}

// A clock T = T0 + kc·t and X' = a while T < thr, b after: p = (T0, kc, thr, a, b) at
// (1, 1/2, 3, 1, 2), t* = (thr − T0)/kc = 4 and τ = (−2, −8, 2, 0, 0). Past it
// X = a·t* + b·(t − t*), so s⁺(X) = (a − b)·τ + t*·[p = a] = (2, 8, −2, 4, 0). The same
// record read as a state switch on T − thr gives the same τ.
static cr::Record record_clock(cr::Reads reads) {
    cr::Record r = state_jump(2, 5);
    r.reads = reads;
    r.t_star = 4.0;
    r.x_before = r.x_after = {3.0, 4.0};
    r.f_before = {0.5, 1.0};
    r.f_after = {0.5, 2.0};
    r.g_x = {1.0, 0.0};
    r.g_p = {0.0, 0.0, -1.0, 0.0, 0.0};
    r.dT_dp = {-2.0, -8.0, 2.0, 0.0, 0.0};
    r.s_before = {1.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0};
    return cr::complete(r);
}

static int test_a_clock_switch_jumps_by_its_schedules_tau() {
    const cr::Record r = record_clock(cr::Reads::Clock);
    CHECK(r.tau == Vec({-2.0, -8.0, 2.0, 0.0, 0.0}));
    CHECK(cr::jump(r).s == Vec({1.0, 2.0, 4.0, 8.0, 0.0, -2.0, 0.0, 4.0, 0.0, 0.0}));
    CHECK(cr::complete(record_clock(cr::Reads::State)).tau == r.tau);
    return 0;
}

// A scheduled crossing keeps its schedule's τ where its surface has no speed: g = (t − T)³ is
// 0 to all orders at T, but T(p) = T is exact, so τ = (1, 0) in (T, X0), and X' = k0 + d·[t > T]
// gives s⁺ = (−d, 1).
static int test_a_scheduled_crossing_takes_its_schedules_tau_where_its_surface_has_no_speed() {
    cr::Record r = state_jump(1, 2);
    r.reads = cr::Reads::Time;
    r.t_star = 2.0;
    r.x_before = r.x_after = {2.0};
    r.f_before = {0.5};
    r.f_after = {2.5};
    r.g_x = {0.0};
    r.g_t = 0.0;
    r.g_p = {0.0, 0.0};
    r.dT_dp = {1.0, 0.0};
    r.s_before = {0.0, 1.0};
    r = cr::complete(r);
    CHECK(cr::kind(r) == cr::Kind::Transversal);
    const cr::Columns c = cr::jump(r);
    CHECK(c.s == Vec({-2.0, 1.0}));
    CHECK(c.refused[0] == cr::Refusal::None);
    return 0;
}

// A row whose flow does not jump keeps its column to the bit: s⁻ + (f⁻ − f⁺)·τ, never
// (s⁻ + f⁻·τ) − f⁺·τ, which at s⁻ = 0.7, f = 1.1 and τ = 3 gives 0.6999999999999997. So on a
// switch's jump, on an unassigned row of a batch and on a slide's entry.
static int test_a_row_whose_flow_does_not_jump_keeps_its_column_to_the_bit() {
    cr::Record r = state_jump(2, 1);
    r.reads = cr::Reads::Time;
    r.x_before = r.x_after = {1.0, 1.0};
    r.f_before = {1.1, 0.5};
    r.f_after = {1.1, 2.5};
    r.g_x = {0.0, 0.0};
    r.g_t = 1.0;
    r.g_p = {-3.0};
    r.dT_dp = {3.0};
    r.s_before = {0.7, 0.2};
    r = cr::complete(r);
    CHECK(cr::jump(r).s[0] == 0.7);

    cr::Batch b;
    b.n = 2;
    b.np = 1;
    b.s_before = {0.7, 0.2};
    b.f_before = {1.1, 0.5};
    b.f_after = {1.1, 2.5};
    b.tau = {3.0};
    cr::Fire fire;
    fire.rows = {1};
    fire.h_x = {0.0, 1.0};
    fire.h_p = {0.0};
    fire.h_t = {0.0};
    b.fires = {fire};
    CHECK(cr::batch_jump(b)[0] == 0.7);

    cr::Record slide = state_jump(2, 1);
    slide.x_before = slide.x_after = {3.0, 1.0};
    slide.f_before = {2.0, 1.1};
    slide.f_after = {-1.0, 1.1};
    slide.g_x = {1.0, 0.0};
    slide.g_p = {-6.0}; // τ = 3
    slide.s_before = {0.0, 0.7};
    slide = cr::complete(slide);
    CHECK(slide.tau[0] == 3.0);
    const cr::SlideEntry e = cr::slide_entry(slide);
    CHECK(e.f_s[1] == 1.1 && e.s[1] == 0.7);
    return 0;
}

// ── A bend ──────────────────────────────────────────────────────────────────────────────────

// X' = max(t − T, 0): past T, X = X0 + (t − T)²/2, whose column in T, −(t − T), is 0 at T. The
// columns do not jump, whatever the flows read there.
static int test_a_bend_keeps_its_columns() {
    cr::Record r = state_jump(1, 2);
    r.effect = cr::Effect::Bend;
    r.reads = cr::Reads::Time;
    r.t_star = 2.0;
    r.x_before = r.x_after = {1.0};
    r.f_before = {0.0};
    r.f_after = {0.0};
    r.g_x = {0.0};
    r.g_t = 1.0;
    r.g_p = {-1.0, 0.0};
    r.dT_dp = {1.0, 0.0};
    r.s_before = {0.0, 1.0};
    const cr::Columns c = cr::jump(cr::complete(r));
    CHECK(c.s == Vec({0.0, 1.0}));
    CHECK(c.refused[0] == cr::Refusal::None && c.refused[1] == cr::Refusal::None);
    return 0;
}

// ── An event ────────────────────────────────────────────────────────────────────────────────
//
// X' = −a·X and Y' = m·X; when X falls below c, X := r·X + q·time(). p = (a, X0, c, r, q, m).
// t* = ln(X0/c)/a. The assignment reads the state, a parameter and the time, so h_x, h_p and
// h_t all count. Y is not assigned, but its flow jumps with X.

static Vec d_params() { return {0.5, 4.0, 1.0, 0.6, 0.3, 1.5}; }
static double d_tstar(const Vec &p) { return std::log(p[1] / p[2]) / p[0]; }
static Vec d_before(double t, const Vec &p) {
    const double e = std::exp(-p[0] * t);
    return {p[1] * e, p[5] * p[1] * (1.0 - e) / p[0]};
}
static Vec d_after(double t, const Vec &p) {
    const double ts = d_tstar(p);
    const double xp = p[3] * p[2] + p[4] * ts;
    const double ys = p[5] * (p[1] - p[2]) / p[0];
    const double e = std::exp(-p[0] * (t - ts));
    return {xp * e, ys + p[5] * xp * (1.0 - e) / p[0]};
}

static cr::Record record_d() {
    const Vec p = d_params();
    const double t = d_tstar(p);
    cr::Record r;
    r.reads = cr::Reads::State;
    r.effect = cr::Effect::Event;
    r.n = 2;
    r.np = 6;
    r.t_star = t;
    r.x_before = d_before(t, p);
    const double x = r.x_before[0];
    const double xp = p[3] * x + p[4] * t;
    r.x_after = {xp, r.x_before[1]};
    r.f_before = {-p[0] * x, p[5] * x};
    r.f_after = {-p[0] * xp, p[5] * xp};
    r.g_x = {-1.0, 0.0}; // g = c − X
    r.g_p = {0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
    r.s_before = derivative([t](const Vec &q) { return d_before(t, q); }, p);
    cr::Fire fire;
    fire.rows = {0};
    fire.h_x = {p[3], 0.0};
    fire.h_p = {0.0, 0.0, 0.0, x, t, 0.0};
    fire.h_t = {p[4]};
    r.event = fire;
    return cr::complete(r);
}

static int test_an_events_assigned_and_unassigned_rows_match_the_solution() {
    const cr::Record r = record_d();
    CHECK(cr::kind(r) == cr::Kind::Transversal);
    const double t = r.t_star;
    const cr::Columns col = cr::jump(r);
    const Vec fd = derivative([t](const Vec &q) { return d_after(t, q); }, d_params());
    CHECK(columns_near(col.s, fd, 1e-8, 2));
    for (cr::Refusal f : col.refused) {
        CHECK(f == cr::Refusal::None);
    }
    // Alone at its instant, an event reads the state at its trigger, whatever its fire says of
    // the batch it may sit in.
    cr::Record in_batch = r;
    in_batch.event->place = 2;
    in_batch.event->reads_trigger_time = false;
    in_batch.event->armed_by = 1;
    CHECK(cr::jump(in_batch).s == col.s);
    return 0;
}

// An event's trigger is read on its approach alone. X' = −1/2 meets c from above, and the event
// sets X := X − 1, past which X' = 2 carries it back toward c: a slide, were it a switch, but
// an event jumps. τ = −(X0 − c)/(1/2)'s derivative in c, −2, and past it
// X = c − 1 + 2·(t − t*), so s⁺ = 1 − 2·τ = 5.
static int test_an_events_trigger_is_read_on_its_approach_alone() {
    cr::Record r;
    r.reads = cr::Reads::State;
    r.effect = cr::Effect::Event;
    r.n = 1;
    r.np = 1;
    r.x_before = {1.0};
    r.x_after = {0.0};
    r.f_before = {-0.5};
    r.f_after = {2.0};
    r.g_x = {-1.0}; // g = c − X
    r.g_p = {1.0};
    r.s_before = {0.0};
    cr::Fire fire;
    fire.rows = {0};
    fire.h_x = {1.0};
    fire.h_p = {0.0};
    fire.h_t = {0.0};
    r.event = fire;
    r = cr::complete(r);
    CHECK(r.gdot_after.value < 0.0);
    CHECK(cr::kind(r) == cr::Kind::Transversal);
    CHECK(r.tau[0] == -2.0);
    CHECK(cr::jump(r).s == Vec({5.0}));
    return 0;
}

// ── A batch: an event and a switch at one instant (§5) ──────────────────────────────────────
//
// X1' = −a·X1; X2' = k1 while X1 > c and k2 after; and when X1 falls below c, X2 := X2 + J.
// p = (a, X0, c, k1, k2, J). Past t*, X2 = k1·t* + J + k2·(t − t*).

static Vec e_params() { return {0.5, 4.0, 1.0, 2.0, 0.25, 0.7}; }
static double e_tstar(const Vec &p) { return std::log(p[1] / p[2]) / p[0]; }

static int test_an_event_and_a_switch_at_one_instant_jump_once() {
    const Vec p = e_params();
    const double t = e_tstar(p);
    const auto before = [t](const Vec &q) { return Vec{q[1] * std::exp(-q[0] * t), q[3] * t}; };
    const Vec x = before(p);
    // τ is the crossing's, which the event's trigger and the switch share.
    cr::Record sw = state_jump(2, 6);
    sw.t_star = t;
    sw.x_before = sw.x_after = x;
    sw.f_before = {-p[0] * x[0], p[3]};
    sw.f_after = {-p[0] * x[0], p[4]};
    sw.g_x = {-1.0, 0.0};
    sw.g_p = {0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
    sw.s_before = derivative(before, p);
    sw = cr::complete(sw);

    cr::Fire fire;
    fire.rows = {1};
    fire.h_x = {0.0, 1.0};
    fire.h_p = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
    fire.h_t = {0.0};
    cr::Batch b;
    b.n = 2;
    b.np = 6;
    b.s_before = sw.s_before;
    b.f_before = sw.f_before; // the old branches at x⁻
    b.f_after = sw.f_after;   // the new branches at x⁺ (X1 is not assigned, so x⁺ = x⁻ there)
    b.tau = sw.tau;
    b.fires = {fire};
    const Vec s = cr::batch_jump(b);
    const auto after = [t](const Vec &q) {
        const double ts = e_tstar(q);
        return Vec{q[1] * std::exp(-q[0] * t), q[3] * ts + q[5] + q[4] * (t - ts)};
    };
    CHECK(columns_near(s, derivative(after, p), 1e-9, 2));

    // Composed once, it is the switch's jump followed by the event's on the new branches,
    // when the two share τ.
    cr::Record ev;
    ev.reads = cr::Reads::State;
    ev.effect = cr::Effect::Event;
    ev.n = 2;
    ev.np = 6;
    ev.t_star = t;
    ev.x_before = x;
    ev.x_after = {x[0], x[1] + p[5]};
    ev.f_before = sw.f_after;
    ev.f_after = sw.f_after;
    ev.g_x = sw.g_x;
    ev.g_p = sw.g_p;
    ev.s_before = cr::jump(sw).s;
    ev.event = fire;
    ev = cr::complete(ev);
    CHECK(cr::complete(ev).tau == sw.tau); // the switch moved no column that g reads
    CHECK(columns_near(cr::jump(ev).s, s, 16 * kEps, 2));
    return 0;
}

// ── A batch of fires (§4) ───────────────────────────────────────────────────────────────────
//
// X1' = k and X2' = m, with three events at time() = T: A (priority 3) X1 := X1 + J, then
// C (priority 2) X1 := w·X1, then B (priority 1) X2 := s·X1 + X2. B reads X1 at the trigger,
// after C, or after A (armed by A, reading its trigger time), or is canceled.
// p = (k, m, X1, X2, J, w, s, T).

enum class BRead { Start, Previous, ArmedByA, Canceled };

static Vec f_params() { return {0.4, 0.3, 1.0, 0.5, 0.8, 1.5, 2.0, 2.5}; }

static double f_read(BRead v, const Vec &p) {
    const double x1 = p[2] + p[0] * p[7];
    switch (v) {
    case BRead::Start:
        return x1;
    case BRead::Previous:
        return p[5] * (x1 + p[4]);
    case BRead::ArmedByA:
        return x1 + p[4];
    case BRead::Canceled:
        return 0.0;
    }
    return 0.0;
}

static Vec f_after(double t, const Vec &p, BRead v) {
    const double T = p[7];
    const double x1 = p[2] + p[0] * T;
    const double x2 = p[3] + p[1] * T;
    const double x1p = p[5] * (x1 + p[4]);
    const double x2p = v == BRead::Canceled ? x2 : p[6] * f_read(v, p) + x2;
    return {x1p + p[0] * (t - T), x2p + p[1] * (t - T)};
}

static cr::Batch f_batch(BRead v) {
    const Vec p = f_params();
    const double T = p[7];
    const double x1 = p[2] + p[0] * T;
    cr::Batch b;
    b.n = 2;
    b.np = 8;
    b.s_before = {T, 0.0, 0.0, T, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    b.f_before = {p[0], p[1]};
    b.f_after = {p[0], p[1]};
    b.tau = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
    cr::Fire a;
    a.rows = {0};
    a.h_x = {1.0, 0.0};
    a.h_p = {0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
    a.h_t = {0.0};
    a.priority = 3.0;
    a.place = 0;
    a.reads_trigger_time = false;
    cr::Fire c;
    c.rows = {0};
    c.h_x = {p[5], 0.0};
    c.h_p = {0.0, 0.0, 0.0, 0.0, 0.0, x1 + p[4], 0.0, 0.0};
    c.h_t = {0.0};
    c.priority = 2.0;
    c.place = 1;
    c.reads_trigger_time = false;
    cr::Fire bf;
    bf.rows = {1};
    bf.h_x = {p[6], 1.0};
    bf.h_p = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f_read(v, p), 0.0};
    bf.h_t = {0.0};
    bf.priority = 1.0;
    bf.place = 2;
    bf.reads_trigger_time = v != BRead::Previous;
    if (v == BRead::ArmedByA) {
        bf.armed_by = 0;
    }
    bf.canceled = v == BRead::Canceled;
    b.fires = {a, c, bf};
    return b;
}

static int test_a_batch_of_fires_composes_in_place_order_reading_what_each_names() {
    const Vec p = f_params();
    for (BRead v : {BRead::Start, BRead::Previous, BRead::ArmedByA, BRead::Canceled}) {
        const Vec s = cr::batch_jump(f_batch(v));
        const Vec fd = derivative([v, &p](const Vec &q) { return f_after(p[7], q, v); }, p);
        CHECK(columns_near(s, fd, 1e-9, 2));
    }
    return 0;
}

static int test_a_batch_is_composed_by_place_whatever_order_its_fires_are_listed_in() {
    cr::Batch b = f_batch(BRead::ArmedByA);
    const Vec s = cr::batch_jump(b);
    std::reverse(b.fires.begin(), b.fires.end());
    CHECK(cr::batch_jump(b) == s);
    return 0;
}

static int test_a_batch_refuses_an_order_its_record_contradicts() {
    cr::Batch b = f_batch(BRead::Previous);
    b.fires[2].priority = 5.0; // placed last, but of the highest priority
    CHECK_REFUSED(cr::batch_jump(b));
    b = f_batch(BRead::Previous);
    b.fires[1].place = 0; // two fires at place 0
    CHECK_REFUSED(cr::batch_jump(b));
    b = f_batch(BRead::ArmedByA);
    b.fires[2].armed_by = 2; // armed by itself
    CHECK_REFUSED(cr::batch_jump(b));
    b = f_batch(BRead::ArmedByA);
    b.fires[1].canceled = true; // C, canceled by A, cannot arm B
    b.fires[2].armed_by = 1;
    CHECK_REFUSED(cr::batch_jump(b));
    b = f_batch(BRead::Previous);
    b.fires[0].rows = {0, 0};
    b.fires[0].h_x = {1.0, 0.0, 1.0, 0.0};
    b.fires[0].h_p.resize(16);
    b.fires[0].h_t = {0.0, 0.0};
    CHECK_REFUSED(cr::batch_jump(b)); // one species assigned twice by one fire
    b = f_batch(BRead::Previous);
    b.fires[1].priority.reset(); // a fire with no priority goes anywhere
    CHECK(cr::batch_jump(b) == cr::batch_jump(f_batch(BRead::Previous)));
    return 0;
}

// One fire assigns its rows at once: X1 := X2 and X2 := X1 swap them, each reading the state
// before the fire. X1' = k1 and X2' = k2, fired at time() = T; p = (k1, k2, X1, X2, T).
static int test_a_fire_assigns_its_rows_at_once() {
    const Vec p = {0.4, 0.3, 1.0, 0.5, 2.5};
    const double T = p[4];
    cr::Batch b;
    b.n = 2;
    b.np = 5;
    b.s_before = {T, 0.0, 0.0, T, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    b.f_before = {p[0], p[1]};
    b.f_after = {p[0], p[1]};
    b.tau = {0.0, 0.0, 0.0, 0.0, 1.0};
    cr::Fire swap;
    swap.rows = {0, 1};
    swap.h_x = {0.0, 1.0, 1.0, 0.0};
    swap.h_p.assign(10, 0.0);
    swap.h_t = {0.0, 0.0};
    swap.reads_trigger_time = false;
    b.fires = {swap};
    const auto after = [T](const Vec &q) {
        const double x1 = q[2] + q[0] * q[4];
        const double x2 = q[3] + q[1] * q[4];
        return Vec{x2 + q[0] * (T - q[4]), x1 + q[1] * (T - q[4])};
    };
    CHECK(columns_near(cr::batch_jump(b), derivative(after, p), 1e-9, 2));
    return 0;
}

// ── Two time switches at one instant, each column moving one of them ────────────────────────
//
// X' = k0 + d1·[t > c1] + d2·[t > c2] at c1 = c2 = c (coincident_sum's form): τ is (1, 0) for
// switch 1 and (0, 1) for switch 2 in the columns (c1, c2). Jumped one switch after the other
// through the flows between them, either order gives s⁺ = s⁻ − (d1, d2), the columns of
// X = X0 + k0·t + d1·(t − c1) + d2·(t − c2). Where the rate law reads both together,
// k0 + d1·[t > c1 && t > c2], the two orders differ: no derivative there.
static Vec tie_order(double f0, double f1, double f2, double f12, bool first_is_1) {
    const auto one = [](const Vec &s, double fb, double fa, const Vec &tau) {
        cr::Record r = state_jump(1, 2);
        r.reads = cr::Reads::Time;
        r.t_star = 2.0;
        r.x_before = r.x_after = {1.0};
        r.f_before = {fb};
        r.f_after = {fa};
        r.g_x = {0.0};
        r.g_t = 1.0;
        r.g_p = {-tau[0], -tau[1]};
        r.dT_dp = tau;
        r.s_before = s;
        return cr::jump(cr::complete(r)).s;
    };
    const Vec s0 = {0.0, 0.0};
    if (first_is_1) {
        return one(one(s0, f0, f1, {1.0, 0.0}), f1, f12, {0.0, 1.0});
    }
    return one(one(s0, f0, f2, {0.0, 1.0}), f2, f12, {1.0, 0.0});
}

static int test_two_switches_at_one_instant_jump_alike_in_either_order_only_where_they_add() {
    const double k0 = 0.5, d1 = 1.25, d2 = 0.75;
    const Vec sum12 = tie_order(k0, k0 + d1, k0 + d2, k0 + d1 + d2, true);
    const Vec sum21 = tie_order(k0, k0 + d1, k0 + d2, k0 + d1 + d2, false);
    CHECK(sum12 == Vec({-d1, -d2}));
    CHECK(sum21 == sum12);
    const Vec and12 = tie_order(k0, k0, k0, k0 + d1, true);
    const Vec and21 = tie_order(k0, k0, k0, k0 + d1, false);
    CHECK(and12 == Vec({0.0, -d1}));
    CHECK(and21 == Vec({-d1, 0.0}));
    return 0;
}

// ── A slide ─────────────────────────────────────────────────────────────────────────────────
//
// X' = up below L and −dn above; Y' = [X < L], which reads the before branch. p = (up, dn,
// L, X0, Y0) at (2, 1, 3, 1, 0): t* = 1, and X stays at L, so λ = up/(up + dn) = 2/3 and Y
// grows at 1 − λ. Past t*, X = L and Y = Y0 + t* + (1 − λ)·(t − t*), so s⁺(X) = [p = L] and
// s⁺(Y) = [p = Y0] + λ·τ, with τ = (−1/2, 0, 1/2, −1/2, 0).

static cr::Record record_g() {
    cr::Record r = state_jump(2, 5);
    r.t_star = 1.0;
    r.x_before = r.x_after = {3.0, 1.0};
    r.f_before = {2.0, 1.0};
    r.f_after = {-1.0, 0.0};
    r.g_x = {1.0, 0.0}; // g = X − L
    r.g_p = {0.0, 0.0, -1.0, 0.0, 0.0};
    r.s_before = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0};
    return cr::complete(r);
}

static int test_a_slides_entry_is_the_columns_of_the_solution_on_it() {
    const cr::Record r = record_g();
    CHECK(cr::kind(r) == cr::Kind::Slide);
    const cr::SlideEntry e = cr::slide_entry(r);
    CHECK(std::fabs(e.lambda - 2.0 / 3.0) <= kEps);
    CHECK(columns_near(e.f_s, {0.0, 1.0 / 3.0}, 2 * kEps));
    const double l = e.lambda;
    const Vec want = {0.0, -0.5 * l, 0.0, 0.0, 1.0, 0.5 * l, 0.0, -0.5 * l, 0.0, 1.0};
    CHECK(columns_near(e.s, want, 4 * kEps, 2));
    CHECK(cr::jump(r).s == e.s); // a slide is entered, not crossed
    return 0;
}

static int test_a_slides_field_and_columns_stay_on_the_surface() {
    const cr::Record r = record_g();
    const cr::SlideEntry e = cr::slide_entry(r);
    CHECK(cr::zero_to_within_rounding(cr::dot_plus(r.g_x.data(), e.f_s.data(), 2, r.g_t)));
    for (std::size_t j = 0; j < 5; ++j) {
        CHECK(cr::zero_to_within_rounding(
            cr::dot_plus(r.g_x.data(), e.s.data() + 2 * j, 2, r.g_p[j])));
    }
    return 0;
}

// X' = up − a·X below θ = L0 + v·t, −dn above; Y' = w·X below, 0 above. p = (up, a, dn,
// L0, v, X0, w). X rises to θ, which it meets at a t* solved to the double, and slides on it:
// X = θ and Y' = (1 − λ(t))·w·θ(t), with λ from the two normal speeds along θ. The columns
// past t* are differences of that solution, its Y integrated from t*.
static Vec h_params() { return {2.0, 0.3, 1.0, 2.0, 0.1, 0.5, 0.7}; }
static double h_x(double t, const Vec &p) {
    return p[0] / p[1] + (p[5] - p[0] / p[1]) * std::exp(-p[1] * t);
}
static double h_y(double t, const Vec &p) {
    return p[6] * (p[0] * t / p[1] + (p[5] - p[0] / p[1]) * (1.0 - std::exp(-p[1] * t)) / p[1]);
}
static double h_tstar(const Vec &p) {
    return root([&](double t) { return h_x(t, p) - (p[3] + p[4] * t); }, 0.0, 10.0);
}
static Vec h_after(double t, const Vec &p) {
    const double ts = h_tstar(p);
    const auto rate = [&](double u) {
        const double th = p[3] + p[4] * u;
        const double gb = p[0] - p[1] * th - p[4];
        const double ga = -p[2] - p[4];
        return (1.0 - gb / (gb - ga)) * p[6] * th;
    };
    return {p[3] + p[4] * t, h_y(ts, p) + integrate(rate, ts, t)};
}

static int test_a_slide_on_a_moving_threshold_matches_differences_of_its_solution() {
    const Vec p = h_params();
    const double t = h_tstar(p);
    cr::Record r = state_jump(2, 7);
    r.t_star = t;
    r.x_before = r.x_after = {h_x(t, p), h_y(t, p)};
    const double x = r.x_before[0];
    r.f_before = {p[0] - p[1] * x, p[6] * x};
    r.f_after = {-p[2], 0.0};
    r.g_x = {1.0, 0.0}; // g = X − θ
    r.g_t = -p[4];
    r.g_p = {0.0, 0.0, 0.0, -1.0, -t, 0.0, 0.0};
    r.s_before = derivative([t](const Vec &q) { return Vec{h_x(t, q), h_y(t, q)}; }, p);
    r = cr::complete(r);
    CHECK(cr::kind(r) == cr::Kind::Slide);
    const cr::SlideEntry e = cr::slide_entry(r);
    CHECK(std::fabs(e.f_s[0] - p[4]) <= 8 * kEps); // X moves with θ
    const Vec fd = derivative([t](const Vec &q) { return h_after(t, q); }, p);
    CHECK(columns_near(e.s, fd, 1e-8, 2));
    return 0;
}

// ── The edge of a slide ─────────────────────────────────────────────────────────────────────

// A's model with k2 = 0: the after flow holds X on c. The jump is the same whether the state
// crosses or slides (λ = 1), and the run may refuse the columns that move it.
static int test_a_jump_at_the_edge_of_a_slide_is_valued_and_may_be_refused() {
    const cr::Record r = record_a(0.0);
    CHECK(cr::kind(r) == cr::Kind::SlideEdge);
    const cr::Columns c = cr::jump(r);
    CHECK(c.s == Vec({0.0, 0.0, 1.0, 0.0}));
    CHECK(c.refused[0] == cr::Refusal::SlideEdge);
    CHECK(c.refused[1] == cr::Refusal::None); // k2 does not move the crossing
    CHECK(c.refused[2] == cr::Refusal::SlideEdge);
    CHECK(c.refused[3] == cr::Refusal::SlideEdge);
    // The slide's own entry, as λ goes to 1, is the same jump.
    const cr::Columns slide = cr::jump(record_a(-1e-9));
    CHECK(columns_near(slide.s, c.s, 1e-8));
    return 0;
}

// ── Grazing ─────────────────────────────────────────────────────────────────────────────────
//
// g_x = (a, b) and f⁻ = (b·c, −a·c): the flow is tangent to the surface, and ġ⁻ is the
// rounding of a·(b·c) − b·(a·c), not 0 but within it. The after flow adds 1 to X2. Column 0
// moves the crossing; column 1 does not.

static cr::Record record_graze(cr::Effect effect) {
    const double a = 0.1, b = 0.7, c = 0.37;
    cr::Record r = state_jump(2, 2);
    r.effect = effect;
    r.t_star = 1.0;
    r.x_before = r.x_after = {1.0, 2.0};
    r.f_before = {b * c, -(a * c)};
    r.f_after = {b * c, -(a * c) + 1.0};
    r.g_x = {a, b};
    r.g_p = {1.0, 0.0};
    r.s_before = {0.5, 0.25, 0.0, 0.0};
    if (effect == cr::Effect::Event) {
        r.x_after = {1.0, 2.5};
        cr::Fire fire;
        fire.rows = {1};
        fire.h_x = {0.0, 1.0};
        fire.h_p = {0.0, 0.0};
        fire.h_t = {0.0};
        r.event = fire;
    }
    return cr::complete(r);
}

static int test_a_grazing_jump_refuses_the_columns_that_move_it() {
    const cr::Record r = record_graze(cr::Effect::Jump);
    CHECK(r.gdot_before.value != 0.0); // the rounding is there, and the rule sees through it
    CHECK(cr::kind(r) == cr::Kind::Grazing);
    CHECK(std::isnan(r.tau[0]) && r.tau[1] == 0.0);
    const cr::Columns c = cr::jump(r);
    CHECK(c.refused[0] == cr::Refusal::Grazing && std::isnan(c.s[0]) && std::isnan(c.s[1]));
    CHECK(c.refused[1] == cr::Refusal::None && c.s[2] == 0.0 && c.s[3] == 0.0);
    // The kind decides, not a τ written by hand.
    cr::Record h = r;
    h.tau[0] = 1.0; // derived fields written by hand are not read
    h.moves[0] = 0;
    const cr::Columns hc = cr::jump(h);
    CHECK(hc.refused[0] == cr::Refusal::Grazing && std::isnan(hc.s[0]));
    return 0;
}

static int test_a_grazing_bend_keeps_every_column() {
    const cr::Columns c = cr::jump(record_graze(cr::Effect::Bend));
    CHECK(c.s == Vec({0.5, 0.25, 0.0, 0.0}));
    CHECK(c.refused[0] == cr::Refusal::None);
    return 0;
}

static int test_a_grazing_trigger_refuses_the_columns_that_move_it() {
    const cr::Record r = record_graze(cr::Effect::Event);
    CHECK(cr::kind(r) == cr::Kind::Grazing);
    const cr::Columns c = cr::jump(r);
    CHECK(c.refused[0] == cr::Refusal::Grazing && std::isnan(c.s[1]));
    CHECK(c.refused[1] == cr::Refusal::None && c.s[3] == 0.0);
    return 0;
}

// What the rule does not catch (docs/development/tolerance-table.md): a surface the flow
// meets at an inflection, g = (X1 − t0)³ − X2 with X1' = 1 and X2' = 0, located 64 ulps past
// its crossing. There ġ⁻ = 3·δ² is small, but not a cancellation: its one term is that size.
// So the crossing reads as transversal, and the column of an offset c in X2 (g − c), whose
// crossing moves as c^(1/3) and so has no derivative, gets τ = 1/(3·δ²).
static int test_a_cubic_touch_located_past_it_is_read_as_transversal() {
    const double t0 = 1.0;
    double x1 = t0;
    for (int i = 0; i < 64; ++i) {
        x1 = std::nextafter(x1, 2.0);
    }
    const double d = x1 - t0;
    cr::Record r = state_jump(2, 1);
    r.t_star = x1;
    r.x_before = r.x_after = {x1, 0.0};
    r.f_before = {1.0, 0.0};
    r.f_after = {1.0, -1.0};
    r.g_x = {3.0 * d * d, -1.0};
    r.g_p = {-1.0};
    r.s_before = {0.0, 0.0};
    r = cr::complete(r);
    CHECK(cr::kind(r) == cr::Kind::Transversal);
    CHECK(std::fabs(r.tau[0] * 3.0 * d * d - 1.0) <= 4 * kEps);
    return 0;
}

// ── Zero to within its rounding: the two sides of kTermEps ──────────────────────────────────

// a·b − c·d with a·b = c·d exactly, each factor just above 1 and moved 8 ulps (8·ε of its
// size) the way that grows the sum. What is left is input error the rule must read as 0. It
// reads so while kTermEps is at least 13.98; below that, this tangent flow would read as a
// crossing.
static int test_an_exact_zero_with_each_factor_eight_ulps_off_reads_as_zero() {
    auto move = [](double x, int ulps, double toward) {
        for (int i = 0; i < ulps; ++i) {
            x = std::nextafter(x, toward);
        }
        return x;
    };
    const double a = 1.0 + std::ldexp(1.0, -10), b = 1.0 + std::ldexp(1.0, -20);
    const double c = b, d = a;
    const Vec gx = {move(a, 8, 2.0), -move(c, 8, 0.0)};
    const Vec f = {move(b, 8, 2.0), move(d, 8, 0.0)};
    const cr::Sum s = cr::dot_plus(gx.data(), f.data(), 2, 0.0);
    CHECK(s.value == 32 * kEps);
    CHECK(std::fabs(s.value) / (kEps * s.scale) - 2.0 > 13.98); // the bound has to cover it
    CHECK(cr::zero_to_within_rounding(s));
    return 0;
}

// g_x = (1, −1) and f = (1 + 40 ulps, 1): ġ = 40·ε, beyond the rounding of two terms of 1
// each 16·ε off. The rule must read it as a crossing. It reads so while kTermEps is under
// 17.99; at 18 this crossing would read as grazing, and its columns refused.
static int test_a_speed_past_what_rounding_allows_reads_as_a_crossing() {
    double f1 = 1.0;
    for (int i = 0; i < 40; ++i) {
        f1 = std::nextafter(f1, 2.0);
    }
    const Vec gx = {1.0, -1.0};
    const Vec f = {f1, 1.0};
    const cr::Sum s = cr::dot_plus(gx.data(), f.data(), 2, 0.0);
    CHECK(s.value == 40 * kEps);
    CHECK(std::fabs(s.value) / (kEps * s.scale) - 2.0 < 18.0);
    CHECK(cr::sign_beyond_rounding(s) == 1);
    cr::Record r = state_jump(2, 1);
    r.x_before = r.x_after = {0.0, 0.0};
    r.f_before = f;
    r.f_after = {f1 + 1.0, 1.0};
    r.g_x = gx;
    r.g_p = {1.0};
    r.s_before = {0.0, 0.0};
    r = cr::complete(r);
    CHECK(cr::kind(r) == cr::Kind::Transversal);
    CHECK(cr::jump(r).refused[0] == cr::Refusal::None);
    return 0;
}

static int test_a_balanced_one_species_flow_reads_as_zero_with_scale() {
    // Comment 2 on #2055: on X - c, a balanced flow k1 - k2*X at X = k1/k2 can leave a
    // few ulps of rounding error in f[0]. Without flow scale, dot_plus has one term and
    // reads it as a nonzero speed; with f_scale = |k1| + |k2*X| and 2 terms, it reads as 0.
    const double k1 = 3.0;
    const double residual = 4.0 * kEps * k1;
    const Vec gx = {1.0};
    const Vec f = {residual};
    const Vec f_scale = {2.0 * k1};
    const std::vector<std::size_t> f_terms = {2};
    const cr::Sum unscaled = cr::dot_plus(gx.data(), f.data(), 1, 0.0);
    CHECK(cr::sign_beyond_rounding(unscaled) == 1);
    const cr::Sum scaled =
        cr::dot_plus_scaled(gx.data(), f.data(), f_scale.data(), f_terms.data(), 1, 0.0);
    CHECK(cr::zero_to_within_rounding(scaled));
    CHECK(cr::sign_beyond_rounding(scaled) == 0);
    cr::Record r = state_jump(1, 0);
    r.x_before = r.x_after = {1.0};
    r.f_before = {residual};
    r.f_after = {-1.0};
    r.f_before_scale = f_scale;
    r.f_before_terms = f_terms;
    r.g_x = {1.0};
    CHECK(cr::kind(r) == cr::Kind::Grazing);
    return 0;
}

static int test_a_sum_counts_only_its_nonzero_terms() {
    const Vec a = {1.0, 0.0, 2.0};
    const Vec b = {3.0, 5.0, 0.0};
    const cr::Sum s = cr::dot_plus(a.data(), b.data(), 3, -1.0);
    CHECK(s.value == 2.0 && s.scale == 4.0 && s.terms == 2);
    CHECK(cr::rounding_bound(s) == (2.0 + cr::kTermEps) * kEps * 4.0);
    return 0;
}

// ── G9: the side a state on its surface takes ───────────────────────────────────────────────

static cr::Sum speed(int sign) {
    // A speed of 1 toward g's sign, or one within its rounding.
    if (sign == 0) {
        return cr::Sum{1e-17, 1.0, 2};
    }
    return cr::Sum{static_cast<double>(sign), 1.0, 1};
}

static int test_g9_takes_each_of_its_six_cases() {
    struct Row {
        int w, o; // +1 toward W's side, −1 toward O's, 0 holds
        int branch_is_w;
        cr::Motion motion;
        int rule_case;
        bool more;
    };
    const Row rows[] = {
        {-1, -1, 0, cr::Motion::Crosses, 1, false}, {-1, +1, 0, cr::Motion::Slides, 2, false},
        {-1, 0, 0, cr::Motion::Parks, 3, false},    {+1, +1, 1, cr::Motion::Leaves, 4, false},
        {+1, 0, 1, cr::Motion::Leaves, 4, false},   {0, +1, 1, cr::Motion::Parks, 5, false},
        {0, 0, 1, cr::Motion::Parks, 5, false},     {+1, -1, 1, cr::Motion::Leaves, 6, true},
        {0, -1, 1, cr::Motion::Parks, 6, true},
    };
    for (int side : {+1, -1}) {
        for (const Row &row : rows) {
            cr::OnSurface on;
            on.written = 7;
            on.other = 8;
            on.written_side = side;
            on.written_speed = speed(side * row.w);
            on.other_speed = speed(side * row.o);
            const cr::Side got = cr::side_on_surface(on);
            CHECK(got.branch == (row.branch_is_w ? 7 : 8));
            CHECK(got.motion == row.motion);
            CHECK(got.rule_case == row.rule_case);
            CHECK(got.more_than_one_solution == row.more);
        }
    }
    cr::OnSurface bad;
    bad.written_side = 0;
    CHECK_REFUSED(cr::side_on_surface(bad));
    return 0;
}

// At its own located crossing the condition as written gives the after branch (the state is
// a hair past the surface), and G9's rule agrees with the record's kind.
static int test_g9_at_a_located_crossing_agrees_with_its_kind() {
    struct Row {
        int before, after;
        cr::Kind kind;
        int rule_case;
        int branch;
    };
    const Row rows[] = {
        {+1, +1, cr::Kind::Transversal, 4, 1}, {+1, -1, cr::Kind::Slide, 2, 0},
        {0, +1, cr::Kind::Grazing, 4, 1},      {+1, 0, cr::Kind::SlideEdge, 5, 1},
        {-1, +1, cr::Kind::Receding, 6, 1},    {-1, -1, cr::Kind::Receding, 1, 0},
    };
    for (const Row &row : rows) {
        CHECK(cr::classify(speed(row.before), speed(row.after)) == row.kind);
        cr::OnSurface on;
        on.written = 1;
        on.other = 0;
        on.written_side = +1; // the after side is g > 0
        on.written_speed = speed(row.after);
        on.other_speed = speed(row.before);
        const cr::Side got = cr::side_on_surface(on);
        CHECK(got.rule_case == row.rule_case);
        CHECK(got.branch == row.branch);
    }
    return 0;
}

// ── What a record refuses ───────────────────────────────────────────────────────────────────

static int test_a_record_that_breaks_its_shape_is_refused() {
    cr::Record r = record_a(0.5);
    r.g_p.pop_back();
    CHECK_REFUSED(cr::complete(r));
    r = record_a(0.5);
    r.f_after[0] = kNaN;
    CHECK_REFUSED(cr::complete(r));
    r = record_a(0.5);
    r.x_before = r.x_after = {kNaN}; // read by nothing else, so refused by its own check
    CHECK_REFUSED(cr::complete(r));
    r = record_a(0.5);
    r.x_after[0] = std::nextafter(r.x_after[0], 4.0); // a switch's state moved
    CHECK_REFUSED(cr::complete(r));
    r = record_a(0.5);
    r.effect = cr::Effect::Event; // with no fire
    CHECK_REFUSED(cr::complete(r));
    r = record_a(0.5);
    r.reads = cr::Reads::Time; // with no ∂T/∂p
    CHECK_REFUSED(cr::complete(r));
    CHECK_REFUSED(cr::slide_entry(record_a(0.5))); // not a slide
    cr::Record ev = record_d();
    ev.event->canceled = true;
    CHECK_REFUSED(cr::jump(ev));
    return 0;
}

static int test_a_receding_record_is_left_to_the_side_rule() {
    cr::Record r = record_a(0.5);
    r.f_before = {-2.0};
    r = cr::complete(r);
    CHECK(cr::kind(r) == cr::Kind::Receding);
    CHECK_REFUSED(cr::jump(r));
    return 0;
}

// A fire armed by a fire of the batch joins it once that fire has run, so it may come after
// it whatever the two priorities. A (priority 1) X1 := X1 + J arms B (priority 10), which
// reads its trigger time, the state A left: X2 := s·X1 + X2.
static int test_a_fire_armed_in_the_batch_may_follow_one_of_lower_priority() {
    const Vec p = f_params();
    cr::Batch b = f_batch(BRead::ArmedByA);
    b.fires.erase(b.fires.begin() + 1); // no C
    b.fires[0].priority = 1.0;
    b.fires[1].place = 1;
    b.fires[1].priority = 10.0;
    const auto after = [&p](const Vec &q) {
        const double T = q[7];
        const double x1 = q[2] + q[0] * T + q[4];
        const double x2 = q[6] * x1 + q[3] + q[1] * T;
        return Vec{x1 + q[0] * (p[7] - T), x2 + q[1] * (p[7] - T)};
    };
    CHECK(columns_near(cr::batch_jump(b), derivative(after, p), 1e-9, 2));
    // Armed before the batch, B would have been waiting when A fired, and gone first.
    b.fires[1].armed_by.reset();
    CHECK_REFUSED(cr::batch_jump(b));
    // Armed by A, B waits while C (priority 2) fires, and would have gone first.
    cr::Batch abc = f_batch(BRead::ArmedByA);
    abc.fires[2].priority = 10.0;
    CHECK_REFUSED(cr::batch_jump(abc));
    return 0;
}

// A canceled fire was waiting until the fire just before it canceled it. Of higher priority
// than a fire placed before it, it would have gone first; placed right after the fire that
// canceled it, it waited on nothing after, whatever its priority; and a canceled fire fires
// nothing, so a fire after it may be of higher priority.
static int test_a_canceled_fire_keeps_the_place_of_its_canceling() {
    cr::Batch b = f_batch(BRead::Canceled); // A 3, C 2, B 1 (canceled, after C)
    CHECK(cr::batch_jump(b) == cr::batch_jump(f_batch(BRead::Canceled)));
    b.fires[2].priority = 10.0; // waiting at A and at C, with the higher priority
    CHECK_REFUSED(cr::batch_jump(b));
    b = f_batch(BRead::Canceled);
    b.fires[1].canceled = true; // C, canceled by A, is placed after A
    b.fires[2].canceled = false;
    b.fires[2].priority = 2.5; // B fires after C's place, above C's priority
    CHECK(!std::isnan(cr::batch_jump(b)[0]));
    b = f_batch(BRead::Canceled);
    b.fires[0].canceled = true; // nothing before A could have canceled it
    b.fires[2].canceled = false;
    CHECK_REFUSED(cr::batch_jump(b));
    return 0;
}

// A numerator that is small, but exact, is kept: g_x = (1, −1) against s⁻ = (1 + 4ε, 1) gives
// 4ε, and with ġ⁻ = 1e-9 and a jump of 1e6 in X1 its share of s⁺ is 4ε·1e15, about 0.89.
static int test_a_small_numerator_is_kept_as_computed() {
    cr::Record r = state_jump(2, 1);
    r.x_before = r.x_after = {0.0, 0.0};
    r.f_before = {1e-9, 0.0};
    r.f_after = {1e-9 + 1e6, 0.0};
    r.g_x = {1.0, -1.0};
    r.g_p = {0.0};
    r.s_before = {1.0 + 4 * kEps, 1.0};
    r = cr::complete(r);
    CHECK(r.tau[0] == -4 * kEps / 1e-9);
    CHECK(r.moves[0] == 1);
    const double want = (1.0 + 4 * kEps) + 1e6 * 4 * kEps / 1e-9;
    CHECK(std::fabs(cr::jump(r).s[0] - want) <= 4 * kEps * want);
    return 0;
}

// At a graze a column whose numerator only rounds near 0 cannot be told from one that moves
// the crossing, and is refused with it. One whose numerator has no term at all is valued.
static int test_a_grazing_column_whose_numerator_rounds_near_zero_is_refused() {
    cr::Record r = record_graze(cr::Effect::Jump);
    r.np = 4;
    r.g_p = {1.0, 0.0, -0.3, -0.7};
    // 0.1·3 − 0.3 rounds to 5.6e-17; 0.7·1 − 0.7 is exactly 0, from two terms
    r.s_before = {0.5, 0.25, 0.0, 0.0, 3.0, 0.0, 0.0, 1.0};
    r = cr::complete(r);
    const cr::Sum num = cr::dot_plus(r.g_x.data(), r.s_before.data() + 4, 2, r.g_p[2]);
    CHECK(cr::zero_to_within_rounding(num));
    const cr::Columns c = cr::jump(r);
    CHECK(c.refused[0] == cr::Refusal::Grazing);
    CHECK(c.refused[1] == cr::Refusal::None);
    CHECK(c.refused[2] == cr::Refusal::Grazing && std::isnan(c.s[4]));
    CHECK(c.refused[3] == cr::Refusal::Grazing && std::isnan(c.s[6]));
    return 0;
}

// Every function fills the derived fields again from the record's own: a record never
// completed, or one whose τ and moves were written over, jumps as its inputs say.
static int test_a_records_derived_fields_are_never_taken_on_trust() {
    cr::Record raw = record_a(0.5);
    raw.tau.clear();
    raw.moves.clear();
    raw.gdot_before = cr::Sum{};
    raw.gdot_after = cr::Sum{};
    CHECK(cr::kind(raw) == cr::Kind::Transversal);
    CHECK(cr::jump(raw).s == Vec({0.25, 0.0, 0.75, 0.25}));
    cr::Record wrong = record_a(0.5);
    wrong.tau[0] = kNaN;
    wrong.moves[0] = 0;
    CHECK(cr::jump(wrong).s == Vec({0.25, 0.0, 0.75, 0.25}));
    cr::Record slide = record_g();
    const cr::SlideEntry e = cr::slide_entry(slide);
    slide.tau.assign(5, 0.0);
    slide.gdot_after = slide.gdot_before; // reads as transversal, were it trusted
    const cr::SlideEntry again = cr::slide_entry(slide);
    CHECK(again.s == e.s && again.lambda == e.lambda);
    return 0;
}

// Each check of a record's shape and values refuses what it is for.
static int test_every_check_of_a_record_refuses_what_it_is_for() {
    const double big = 1e200;
    const std::vector<std::function<void(cr::Record &)>> records = {
        [](cr::Record &r) { r.s_before[1] = kNaN; },
        [](cr::Record &r) { r.t_star = kNaN; },
        [](cr::Record &r) { r.g_t = std::numeric_limits<double>::infinity(); },
        [](cr::Record &r) { r.g_x[0] = kNaN; },
        [](cr::Record &r) { r.g_p[0] = kNaN; },
        [](cr::Record &r) { r.x_after.push_back(1.0); },
        [](cr::Record &r) { r.b_after.push_back(1); },
        [big](cr::Record &r) {
            r.g_x = {big};
            r.f_before = {big};
        },
        [big](cr::Record &r) {
            r.g_x = {big};
            r.f_before = {1.0 / big};
            r.f_after = {0.5 / big};
            r.s_before[0] = big;
        },
    };
    for (const auto &change : records) {
        cr::Record r = record_a(0.5);
        change(r);
        CHECK_REFUSED(cr::complete(r));
        CHECK_REFUSED(cr::jump(r));
    }
    cr::Record t = record_a(0.5);
    t.reads = cr::Reads::Time;
    t.dT_dp = {0.0, 0.0, kNaN, 0.0};
    CHECK_REFUSED(cr::complete(t));

    const std::vector<std::function<void(cr::Fire &)>> fires = {
        [](cr::Fire &f) { f.h_x[0] = kNaN; }, [](cr::Fire &f) { f.h_p[3] = kNaN; },
        [](cr::Fire &f) { f.h_t[0] = kNaN; }, [](cr::Fire &f) { f.priority = kNaN; },
        [](cr::Fire &f) { f.rows = {2}; },    [](cr::Fire &f) { f.h_t.clear(); },
    };
    for (const auto &change : fires) {
        cr::Record r = record_d();
        change(*r.event);
        CHECK_REFUSED(cr::complete(r));
        cr::Batch b = f_batch(BRead::Previous);
        change(b.fires[0]);
        CHECK_REFUSED(cr::batch_jump(b));
    }
    const std::vector<std::function<void(cr::Batch &)>> batches = {
        [](cr::Batch &b) { b.s_before[0] = kNaN; },
        [](cr::Batch &b) { b.f_before[0] = kNaN; },
        [](cr::Batch &b) { b.f_after[1] = kNaN; },
        [](cr::Batch &b) { b.tau[7] = std::numeric_limits<double>::infinity(); },
        [](cr::Batch &b) { b.tau.pop_back(); },
    };
    for (const auto &change : batches) {
        cr::Batch b = f_batch(BRead::Previous);
        change(b);
        CHECK_REFUSED(cr::batch_jump(b));
    }
    cr::Batch nan_tau = f_batch(BRead::Previous);
    nan_tau.tau[7] = kNaN; // a refused column comes back NaN, the rest as they are
    const Vec s = cr::batch_jump(nan_tau);
    const Vec whole = cr::batch_jump(f_batch(BRead::Previous));
    CHECK(std::isnan(s[14]) && std::isnan(s[15]));
    CHECK(Vec(s.begin(), s.begin() + 14) == Vec(whole.begin(), whole.begin() + 14));

    cr::Record bend_slide = record_g();
    bend_slide.effect = cr::Effect::Bend; // its speeds read as a slide, but a bend never slides
    CHECK(cr::kind(bend_slide) == cr::Kind::Slide);
    CHECK_REFUSED(cr::slide_entry(bend_slide));
    return 0;
}

// True where the compiler fused a·b − 1 into one rounding: (1 + 2⁻²⁷)(1 − 2⁻²⁷) − 1 is −2⁻⁵⁴
// fused and 0 apart.
static bool contracted() {
    volatile double a = 1.0 + std::ldexp(1.0, -27);
    volatile double b = 1.0 - std::ldexp(1.0, -27);
    const double x = a;
    const double y = b;
    return x * y - 1.0 != 0.0;
}

int main() {
    std::cout << "Crossing record (#1781 phase 3.2)\n";
    if (contracted()) {
        std::cout << "  built with floating-point contraction: build with -ffp-contract=off\n";
        return 1;
    }
    RUN_TEST(test_tau_of_a_state_switch_is_the_implicit_function_formula);
    RUN_TEST(test_a_jump_is_the_columns_of_the_solution_past_it);
    RUN_TEST(test_a_jump_on_one_species_of_two_matches_the_closed_form);
    RUN_TEST(test_the_jump_carries_on_to_the_differences_of_the_run_past_it);
    RUN_TEST(test_tau_on_a_moving_threshold_is_the_derivative_of_the_solved_crossing);
    RUN_TEST(test_a_jump_on_a_moving_threshold_matches_differences_of_the_solution);
    RUN_TEST(test_a_time_switch_jumps_by_its_schedules_tau);
    RUN_TEST(test_a_clock_switch_jumps_by_its_schedules_tau);
    RUN_TEST(test_a_scheduled_crossing_takes_its_schedules_tau_where_its_surface_has_no_speed);
    RUN_TEST(test_a_row_whose_flow_does_not_jump_keeps_its_column_to_the_bit);
    RUN_TEST(test_a_bend_keeps_its_columns);
    RUN_TEST(test_an_events_assigned_and_unassigned_rows_match_the_solution);
    RUN_TEST(test_an_events_trigger_is_read_on_its_approach_alone);
    RUN_TEST(test_an_event_and_a_switch_at_one_instant_jump_once);
    RUN_TEST(test_a_batch_of_fires_composes_in_place_order_reading_what_each_names);
    RUN_TEST(test_a_batch_is_composed_by_place_whatever_order_its_fires_are_listed_in);
    RUN_TEST(test_a_batch_refuses_an_order_its_record_contradicts);
    RUN_TEST(test_a_fire_assigns_its_rows_at_once);
    RUN_TEST(test_two_switches_at_one_instant_jump_alike_in_either_order_only_where_they_add);
    RUN_TEST(test_a_slides_entry_is_the_columns_of_the_solution_on_it);
    RUN_TEST(test_a_slides_field_and_columns_stay_on_the_surface);
    RUN_TEST(test_a_slide_on_a_moving_threshold_matches_differences_of_its_solution);
    RUN_TEST(test_a_jump_at_the_edge_of_a_slide_is_valued_and_may_be_refused);
    RUN_TEST(test_a_grazing_jump_refuses_the_columns_that_move_it);
    RUN_TEST(test_a_grazing_bend_keeps_every_column);
    RUN_TEST(test_a_grazing_trigger_refuses_the_columns_that_move_it);
    RUN_TEST(test_a_cubic_touch_located_past_it_is_read_as_transversal);
    RUN_TEST(test_an_exact_zero_with_each_factor_eight_ulps_off_reads_as_zero);
    RUN_TEST(test_a_speed_past_what_rounding_allows_reads_as_a_crossing);
    RUN_TEST(test_a_balanced_one_species_flow_reads_as_zero_with_scale);
    RUN_TEST(test_a_sum_counts_only_its_nonzero_terms);
    RUN_TEST(test_g9_takes_each_of_its_six_cases);
    RUN_TEST(test_g9_at_a_located_crossing_agrees_with_its_kind);
    RUN_TEST(test_a_fire_armed_in_the_batch_may_follow_one_of_lower_priority);
    RUN_TEST(test_a_canceled_fire_keeps_the_place_of_its_canceling);
    RUN_TEST(test_a_small_numerator_is_kept_as_computed);
    RUN_TEST(test_a_grazing_column_whose_numerator_rounds_near_zero_is_refused);
    RUN_TEST(test_a_records_derived_fields_are_never_taken_on_trust);
    RUN_TEST(test_every_check_of_a_record_refuses_what_it_is_for);
    RUN_TEST(test_a_record_that_breaks_its_shape_is_refused);
    RUN_TEST(test_a_receding_record_is_left_to_the_side_rule);
    std::cout << "\n" << tests_passed << "/" << tests_run << " tests passed\n";
    return tests_passed == tests_run ? 0 : 1;
}
