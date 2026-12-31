// The screen of a held run's steps (held_screen.hpp).

#include "held_screen.hpp"

#include "held_crossing_sides.hpp"
#include "held_engine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace bngsim {

namespace {

bool holds(const std::vector<RootHit> &hits, const RootHit &one) {
    return std::any_of(hits.begin(), hits.end(), [&](const RootHit &h) {
        return h.surface == one.surface && h.boundary == one.boundary &&
               h.event_idx == one.event_idx;
    });
}

} // namespace

CvodeSimulator::Impl::HeldStepScreen::HeldStepScreen(Impl &impl, const HeldSolver &solver,
                                                     HeldRootRuntime &roots,
                                                     const SensitivityState *sens, double t0,
                                                     double t_end)
    : impl_(impl), solver_(solver), roots_(roots), sens_(sens), n_(impl.model.n_species()),
      m_(roots.n_cvode_roots), dky_(N_VNew_Serial(static_cast<sunindextype>(n_), solver.ctx)),
      clock_(impl, solver_, roots, sens, t0, t_end), g_start_(static_cast<std::size_t>(m_), 0.0),
      g_end_(static_cast<std::size_t>(m_), 0.0), g_tmp_(static_cast<std::size_t>(m_), 0.0),
      rootsfound_(static_cast<std::size_t>(m_), 0) {}

// CVODES' own differencing moves a parameter to read a column's right-hand side, so a run
// with columns puts the parameters back first.
void CvodeSimulator::Impl::HeldStepScreen::eval_there(double there, const double *x,
                                                      std::vector<double> &out) {
    evaluated_at_ = std::numeric_limits<double>::quiet_NaN();
    if (sens_ != nullptr)
        impl_.restore_nominal_params(*sens_);
    roots_.eval_all_cvode(impl_.model, there, x, out.data());
}

void CvodeSimulator::Impl::HeldStepScreen::end_at(double t, const double *x) {
    eval(t, x, g_end_);
    if (roots_.sides != nullptr)
        roots_.sides->note_those_off();
}

// A function has the same sign without a side that the state is off as with it.
void CvodeSimulator::Impl::HeldStepScreen::move_on() {
    g_start_ = g_end_;
    if (roots_.sides != nullptr)
        roots_.sides->let_go_of_those_off();
}

const double *CvodeSimulator::Impl::HeldStepScreen::state_at(double t) {
    evaluated_at_ = std::numeric_limits<double>::quiet_NaN();
    if (CVodeGetDky(solver_.mem, static_cast<sunrealtype>(t), 0, dky_) != CV_SUCCESS)
        return nullptr;
    return N_VGetArrayPointer(dky_);
}

// The functions at `t` on the step, into g_tmp_.
bool CvodeSimulator::Impl::HeldStepScreen::eval_at(double t) {
    const double *x = state_at(t);
    if (x == nullptr)
        return false;
    eval(t, x, g_tmp_);
    return true;
}

// CVODES' polynomials on the last step, by their derivatives at its end. False where the
// functions may read more than their species' values (one that ends a slide reads the flows), or
// CVODES does not give them.
bool CvodeSimulator::Impl::HeldStepScreen::take_polynomials() {
    if (roots_.reads.full || roots_.sliding() ||
        CVodeGetCurrentTime(solver_.mem, &t_end_) != CV_SUCCESS ||
        CVodeGetLastOrder(solver_.mem, &order_) != CV_SUCCESS || order_ < 1)
        return false;
    while (static_cast<int>(derivatives_.size()) <= order_)
        derivatives_.emplace_back(N_VNew_Serial(static_cast<sunindextype>(n_), solver_.ctx));
    const std::size_t width = static_cast<std::size_t>(order_) + 1;
    coefficients_.resize(roots_.read_species.size() * width);
    double factorial = 1.0;
    for (int k = 0; k <= order_; ++k) {
        N_Vector dk = derivatives_[static_cast<std::size_t>(k)];
        if (CVodeGetDky(solver_.mem, t_end_, k, dk) != CV_SUCCESS)
            return false;
        factorial *= std::max(k, 1);
        const double *d = N_VGetArrayPointer(dk);
        for (std::size_t s = 0; s < roots_.read_species.size(); ++s)
            coefficients_[s * width + static_cast<std::size_t>(order_ - k)] =
                d[roots_.read_species[s]] / factorial;
    }
    x_read_.resize(static_cast<std::size_t>(n_), 0.0);
    evaluated_at_ = std::numeric_limits<double>::quiet_NaN();
    if (sens_ != nullptr)
        impl_.restore_nominal_params(*sens_);
    return true;
}

// The functions at `t` on the step, into g_tmp_, after take_polynomials().
void CvodeSimulator::Impl::HeldStepScreen::eval_on_polynomials(double t) {
    const double dt = t - static_cast<double>(t_end_);
    const double *c = coefficients_.data();
    for (const int i : roots_.read_species) {
        double v = *c++;
        for (int k = 0; k < order_; ++k)
            v = v * dt + *c++;
        x_read_[static_cast<std::size_t>(i)] = v;
    }
    roots_.eval_all_from_read_species(impl_.model, run_time(t), x_read_.data(), g_tmp_.data());
}

// How far a root of function `j` is narrowed: to the root tolerance, or, where it reads the
// time alone, to two doubles side by side (contract D11).
double CvodeSimulator::Impl::HeldStepScreen::width_of_root(int j) const {
    return roots_.reads_time_alone(j) ? 0.0 : root_tol_;
}

// The bracket [lo, hi] of a change of sign of function `j`, narrowed to width_of_root().
// Its far end, where the sign has changed (contract G3).
double CvodeSimulator::Impl::HeldStepScreen::bisect_sign(int j, double lo, double hi, double g_lo) {
    const double width = width_of_root(j);
    for (int iter = 0; iter < 100 && hi - lo > width; ++iter) {
        const double mid = 0.5 * (lo + hi);
        if (!(mid > lo && mid < hi) || !eval_at(mid))
            break;
        const double g = g_tmp_[static_cast<std::size_t>(j)];
        if (!std::isfinite(g))
            break;
        if (g == 0.0 || (g > 0.0) != (g_lo > 0.0)) {
            hi = mid;
        } else {
            lo = mid;
            g_lo = g;
        }
    }
    return hi;
}

// As bisect_sign, for function `j` at zero at `lo` and on the wrong side of its branch at
// `hi`.
double CvodeSimulator::Impl::HeldStepScreen::bisect_parked_exit(int j, double lo, double hi) {
    const double width = width_of_root(j);
    for (int iter = 0; iter < 100 && hi - lo > width; ++iter) {
        const double mid = 0.5 * (lo + hi);
        if (!(mid > lo && mid < hi) || !eval_at(mid))
            break;
        if (roots_.is_wrong_side(j, g_tmp_[static_cast<std::size_t>(j)]))
            hi = mid;
        else
            lo = mid;
    }
    return hi;
}

double CvodeSimulator::Impl::HeldStepScreen::rounding_of(int j, double t) {
    int surface = -1, boundary = 0;
    roots_.decode_cvode_slot(j, surface, boundary);
    if (surface < 0 || boundary != 0 || roots_.slid_along(surface))
        return 0.0;
    const HeldRoot &root = roots_.plan->roots[static_cast<std::size_t>(surface)];
    if (!root.reads_state || root.surface_kind != HeldSurfaceKind::Zero)
        return 0.0;
    const double *x = state_at(t);
    if (x == nullptr)
        return 0.0;
    if (sens_ != nullptr)
        impl_.restore_nominal_params(*sens_);
    std::vector<int> species;
    std::vector<double> gx;
    double gt = 0.0;
    const double there = run_time(t);
    held_eval_root_grad(impl_.model, &roots_, surface, there, x, species, gx, gt);
    const double rounding = held_rounding_g(x, species, gx, gt * there);
    return std::isfinite(rounding) ? rounding : 0.0;
}

bool CvodeSimulator::Impl::HeldStepScreen::stood_on(int j) {
    double furthest = 0.0;
    for (int p = 0; p <= last_; ++p)
        furthest = std::max(furthest, std::fabs(g_at(p, j)));
    return on_it_from(t_a_, t_b_, j, furthest);
}

// Beside a pole of the residual its rounding is without bound, and a stretch often ends at one: a
// state that rests on the surface is on it to the rounding of every point of the stretch.
bool CvodeSimulator::Impl::HeldStepScreen::on_it_from(double t_a, double t_b, int j, double g) {
    return g <= rounding_of(j, t_b) && g <= rounding_of(j, t_a) &&
           g <= rounding_of(j, 0.5 * (t_a + t_b));
}

// Function `j` crosses at `t`, or just after the start of the stretch where the bracket
// closed on that.
void CvodeSimulator::Impl::HeldStepScreen::add(int j, double t, int direction, bool parked_exit) {
    if (t <= t_a_ && t_b_ > t_a_)
        t = std::nextafter(t_a_, t_b_);
    RootHit hit;
    roots_.decode_cvode_slot(j, hit.surface, hit.boundary);
    hit.event_idx = roots_.decode_event_idx(j);
    hit.direction = direction;
    hit.parked_exit = hit.surface >= 0 && hit.boundary == 0 && (parked_exit || g_at(0, j) == 0.0);
    if (hit.event_idx >= 0 || (hit.surface >= 0 && !stood_on(j)))
        found_.push_back({t, hit});
}

// On the way to a zero a function is about half as large at each halving of the time left, and at
// least somewhat smaller however flat or steep the zero is. On the way to a pole it is twice as
// large (`tan(Y)`), and on the way to a jump as large as it was (`atan(1/Y)`). It is read far
// enough before `t` for its value to be more than rounding. One that reads the very same further
// back is on a tread of its rounding, as `(B + 2e6) - (thr + 2e6)` is, and says nothing yet.
bool CvodeSimulator::Impl::HeldStepScreen::leaps(int j, int direction, double t_from, double t,
                                                 double root_tol) {
    const auto uj = static_cast<std::size_t>(j);
    const auto size_at = [&](double at) {
        return eval_at(at) ? std::fabs(g_tmp_[uj]) : std::numeric_limits<double>::quiet_NaN();
    };
    const double least =
        std::max(root_tol, 4.0 * std::numeric_limits<double>::epsilon() * std::fabs(t));
    bool any_read = false;
    for (double before = 8.0 * least; t - 2.0 * before >= t_from; before *= 4.0) {
        const double size = size_at(t - before);
        if (!std::isfinite(size))
            return false;
        if (size >= HeldRootRuntime::kAtAPole)
            return true;
        any_read = true;
        const double rounding = rounding_of(j, t - before);
        if (size == 0.0 || size <= 8.0 * rounding)
            continue;
        const double size_before = size_at(t - 2.0 * before);
        if (size != size_before)
            return size > 0.9 * size_before; // NaN is not
    }
    // The run started on the pole, or too near it to read the way there.
    if (size_at(t_from) >= HeldRootRuntime::kAtAPole)
        return true;
    // The way there is flat, or it is too short to read: another root, or an event, was just before
    // `t`. A function with a zero there changes sign the way its slope along the flow says.
    return (any_read || !goes_with_its_slope(j, direction, t)) && leaps_beside(j, t);
}

// Whether the change of function `j` at `t`, up or down by `direction`, is the way its gradient
// and the flow have it go. Across a pole or a jump it is the other way, or the gradient is 0 or
// not a number.
bool CvodeSimulator::Impl::HeldStepScreen::goes_with_its_slope(int j, int direction, double t) {
    int surface = -1, boundary = 0;
    roots_.decode_cvode_slot(j, surface, boundary);
    const double *at = state_at(t);
    if (surface < 0 || at == nullptr)
        return false;
    const std::vector<double> x(at, at + n_);
    if (sens_ != nullptr)
        impl_.restore_nominal_params(*sens_);
    std::vector<int> species;
    std::vector<double> gx;
    double slope = 0.0;
    held_eval_root_grad(impl_.model, &roots_, surface, run_time(t), x.data(), species, gx, slope);
    if (CVodeGetDky(solver_.mem, static_cast<sunrealtype>(t), 1, dky_) != CV_SUCCESS)
        return false;
    const double *flow = N_VGetArrayPointer(dky_);
    for (std::size_t k = 0; k < species.size(); ++k)
        slope += gx[k] * flow[species[k]];
    return slope * direction > 0.0; // NaN is not
}

bool CvodeSimulator::Impl::HeldStepScreen::near_rounding(int j, double t) {
    if (!eval_at(t))
        return false;
    const double size = std::fabs(g_tmp_[static_cast<std::size_t>(j)]);
    return size > 0.0 && size <= 8.0 * rounding_of(j, t);
}

// A state that settles at `m` is within a few doubles of it for steps on end, and what `1/(Y - m)`
// reads on them is rounding. So the state and the time are moved off the surface instead, by more
// than rounding, and on until the function reads another value. Off a zero that one is larger, off
// the tread of a rounded function too; off a pole or a jump it is smaller, or without bound:
// `exp(1/(Y - m)) - 2` is -2 for some way below `m`, and past `m` it is infinite.
bool CvodeSimulator::Impl::HeldStepScreen::leaps_beside(int j, double t) {
    int surface = -1, boundary = 0;
    roots_.decode_cvode_slot(j, surface, boundary);
    const double *at = state_at(t);
    if (surface < 0 || at == nullptr)
        return false;
    const std::vector<double> x(at, at + n_);
    if (sens_ != nullptr)
        impl_.restore_nominal_params(*sens_);
    std::vector<int> species;
    std::vector<double> gx;
    double gt = 0.0;
    const double there = run_time(t);
    held_eval_root_grad(impl_.model, &roots_, surface, there, x.data(), species, gx, gt);
    const held::Tolerances tol = solver_.tolerances();
    const auto size_off = [&](double times) {
        std::vector<double> off = x;
        for (std::size_t k = 0; k < species.size(); ++k) {
            const auto i = static_cast<std::size_t>(species[k]);
            const double by =
                std::max(std::ldexp(std::fabs(x[i]), -44), std::ldexp(tol.at(i, x[i]), -10));
            off[i] += (gx[k] < 0.0 ? -times : times) * by;
        }
        eval_there(there + (gt < 0.0 ? -times : times) * std::ldexp(std::fabs(there), -44),
                   off.data(), g_tmp_);
        return std::fabs(g_tmp_[static_cast<std::size_t>(j)]);
    };
    for (int doublings = 0; doublings < 44; doublings += 4) { // to a sixteenth of the state
        const double size = size_off(std::ldexp(1.0, doublings));
        if (size >= HeldRootRuntime::kAtAPole)
            return true;
        const double size_further = size_off(std::ldexp(1.0, doublings + 1));
        if (size != size_further)
            return size_further > 0.0 && size > 0.9 * size_further;
    }
    return false;
}

void CvodeSimulator::Impl::HeldStepScreen::mark_leaps(std::vector<RootHit> &hits, double t_from,
                                                      double t, double root_tol) {
    for (RootHit &hit : hits) {
        if (hit.surface < 0 || hit.grazing_near_miss || roots_.slid_along(hit.surface))
            continue;
        const auto &entry = roots_.roots[static_cast<std::size_t>(hit.surface)];
        const int j = entry.cvode_offset + (hit.boundary > 0 ? 1 : 0);
        // One that rounding had over the surface at the start has no way there to read.
        hit.leaps = hit.parked_exit ? near_rounding(j, t) && leaps_beside(j, t)
                                    : leaps(j, hit.direction, t_from, t, root_tol);
    }
}

void CvodeSimulator::Impl::HeldStepScreen::expect(double crossings) {
    const double points = std::ceil(held::kHeldPointsPerCrossing * crossings);
    points_ = static_cast<int>(std::min<double>(held::kHeldMostScreenPoints,
                                                std::max<double>(held::kHeldScreenPoints, points)));
}

// Every function at the points of the stretch. A stretch of a few doubles has fewer points,
// so that no bracket between two of them is empty.
void CvodeSimulator::Impl::HeldStepScreen::sample() {
    const int n_pts = points_;
    t_pts_.clear();
    t_pts_.push_back(t_a_);
    for (int p = 1; p <= n_pts; ++p) {
        const double frac = static_cast<double>(p) / static_cast<double>(n_pts + 1);
        const double t = t_a_ + frac * (t_b_ - t_a_);
        if (t > t_pts_.back() && t < t_b_)
            t_pts_.push_back(t);
    }
    t_pts_.push_back(t_b_);
    last_ = static_cast<int>(t_pts_.size()) - 1;
    g_pts_.assign(t_pts_.size() * static_cast<std::size_t>(m_),
                  std::numeric_limits<double>::quiet_NaN());
    const auto row = [&](int p) { return g_pts_.begin() + static_cast<std::ptrdiff_t>(p) * m_; };
    std::copy(g_start_.begin(), g_start_.end(), row(0));
    std::copy(g_end_.begin(), g_end_.end(), row(last_));
    on_polynomials_ = take_polynomials();
    for (int p = 1; p < last_; ++p) {
        if (on_polynomials_)
            eval_on_polynomials(t_at(p));
        if (on_polynomials_ || eval_at(t_at(p)))
            std::copy(g_tmp_.begin(), g_tmp_.end(), row(p));
    }
}

CvodeSimulator::Impl::HeldStepScreen::Found
CvodeSimulator::Impl::HeldStepScreen::screen(double t_a, double t_b, double root_tol,
                                             bool with_end) {
    t_a_ = t_a;
    t_b_ = t_b;
    root_tol_ = root_tol;
    evaluated_at_ = std::numeric_limits<double>::quiet_NaN();
    found_.clear();
    sample();
    for (int j = 0; j < m_; ++j) {
        if (roots_.reads_time_alone(j))
            screen_on_the_clock(j, with_end);
        else
            screen_slot(j, with_end);
    }
    Found first;
    for (const Candidate &c : found_)
        first.t = std::min(first.t, c.t);
    for (const Candidate &c : found_)
        if (c.t <= first.t + root_tol)
            first.hits.push_back(c.hit);
    return first;
}

void CvodeSimulator::Impl::HeldStepScreen::screen_slot(int j, bool with_end) {
    const double g0 = g_at(0, j);
    if (!std::isfinite(g0))
        return;
    if (g0 == 0.0) {
        parked_exit(j);
        return;
    }
    if (roots_.is_wrong_side(j, g0)) {
        from_the_wrong_side(j, with_end);
        return;
    }
    const double side = g0 > 0.0 ? 1.0 : -1.0;
    if (!roots_.is_crossing_root(j, -side))
        return;
    int lowest = -1;
    if (sign_change(j, side, with_end, lowest))
        return;
    if (lowest >= 1)
        go_down_a_dip(j, side, lowest);
    const double g_end = g_at(last_, j);
    if (std::isfinite(g_end) && g_end * side > 0.0 && std::fabs(g_end) < std::fabs(g0))
        near_miss(j, t_b_, g_end);
}

// Function `j` starts the stretch at zero: where it leaves for the side its branch does
// not hold.
void CvodeSimulator::Impl::HeldStepScreen::parked_exit(int j) {
    for (int p = 1; p <= last_; ++p) {
        const double g = g_at(p, j);
        if (!roots_.is_wrong_side(j, g))
            continue;
        add(j, bisect_parked_exit(j, t_at(p - 1), t_at(p)), g > 0.0 ? +1 : -1);
        return;
    }
}

// Function `j` starts the stretch on the wrong side of its branch, a rounding error past the
// surface: an event's strict `>` that fired at g = -1e-16, or a switch that kept its branch
// at a root. Where, once it has been on the right side, it goes back to the wrong one.
//
// A switch that only goes further across on a new step is judged again at the first point
// that shows it. On the rest of the step that found the root (`with_end`), the step is
// taken again instead (went_further_across).
void CvodeSimulator::Impl::HeldStepScreen::from_the_wrong_side(int j, bool with_end) {
    const bool judge_again = !with_end && roots_.decode_event_idx(j) < 0;
    bool was_right = false;
    for (int p = 1; p <= last_; ++p) {
        const double g = g_at(p, j);
        if (!std::isfinite(g))
            continue;
        const bool wrong = roots_.is_wrong_side(j, g);
        if (!was_right) {
            was_right = !wrong && g != 0.0;
            if (wrong && judge_again && std::fabs(g) > std::fabs(g_at(p - 1, j))) {
                add(j, t_at(p), g > 0.0 ? +1 : -1, /*parked_exit=*/true);
                return;
            }
        } else if (wrong || g == 0.0) {
            const double g_lo = g_at(p - 1, j);
            add(j, bisect_sign(j, t_at(p - 1), t_at(p), g_lo), g_lo > 0.0 ? -1 : +1);
            return;
        }
    }
}

// Function `j` is zero at the end of the stretch and was already zero just before it, as
// `floor(time / 6) - 2` is once it has got there. CVODES takes such a zero for a root at the
// end of its step, however long before that the function changed.
bool CvodeSimulator::Impl::HeldStepScreen::flat_at_the_end(int j) {
    const double t = t_b_ - 2.0 * root_tol_;
    return g_at(last_, j) == 0.0 && t > t_a_ && eval_at(t) &&
           g_tmp_[static_cast<std::size_t>(j)] == 0.0;
}

// The first change of sign of function `j`, which starts the stretch on `side`. Where there
// is none, `lowest` is the interior point it comes closest to zero at (-1: there is none).
bool CvodeSimulator::Impl::HeldStepScreen::sign_change(int j, double side, bool with_end,
                                                       int &lowest) {
    double least = std::numeric_limits<double>::infinity();
    const int p_end = with_end || flat_at_the_end(j) ? last_ : last_ - 1;
    for (int p = 1; p <= p_end; ++p) {
        const double g = g_at(p, j);
        if (!std::isfinite(g))
            continue;
        if (g * side <= 0.0) {
            add(j, bisect_sign(j, t_at(p - 1), t_at(p), g_at(p - 1, j)), side > 0.0 ? -1 : +1);
            return true;
        }
        if (p < last_ && std::fabs(g) < least) {
            least = std::fabs(g);
            lowest = p;
        }
    }
    return false;
}

// Function `j` comes closest to zero at interior point `lowest`: whether it crosses between
// that point's neighbours, by golden section (graze_close of issue #2071).
void CvodeSimulator::Impl::HeldStepScreen::go_down_a_dip(int j, double side, int lowest) {
    const double g_left = g_at(lowest - 1, j);
    const double g_right = g_at(lowest + 1, j);
    if (!(std::isfinite(g_left) && std::isfinite(g_right) && g_left * side > 0.0 &&
          g_right * side > 0.0 &&
          std::fabs(g_at(lowest, j)) < std::min(std::fabs(g_left), std::fabs(g_right))))
        return;
    const Dip dip = descend(j, side, t_at(lowest - 1), t_at(lowest + 1));
    if (dip.crosses())
        add(j, bisect_sign(j, dip.from, dip.t, g_left), side > 0.0 ? -1 : +1);
    else
        near_miss(j, dip.t, dip.g);
}

CvodeSimulator::Impl::HeldStepScreen::Dip
CvodeSimulator::Impl::HeldStepScreen::descend(int j, double side, double a, double b) {
    const double inv_phi = 0.6180339887498949;
    const auto above_zero = [&](double t) {
        if (eval_at(t) && std::isfinite(g_tmp_[static_cast<std::size_t>(j)]))
            return g_tmp_[static_cast<std::size_t>(j)] * side;
        return std::numeric_limits<double>::infinity();
    };
    double c = b - inv_phi * (b - a);
    double d = a + inv_phi * (b - a);
    double fc = above_zero(c);
    double fd = above_zero(d);
    for (int it = 0; it < held::kHeldScreenGolden; ++it) {
        if (fc <= 0.0)
            return {a, c, fc};
        if (fd <= 0.0)
            return {a, d, fd};
        if (fc < fd) {
            b = d;
            d = c;
            fd = fc;
            c = b - inv_phi * (b - a);
            fc = above_zero(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + inv_phi * (b - a);
            fd = above_zero(d);
        }
    }
    return {a, 0.5 * (a + b), std::min(fc, fd)};
}

// Function `j` reads the time alone: its first crossing of the stretch (held_clock.hpp).
// The points of the stretch are read in any case, and a crossing they show counts too.
void CvodeSimulator::Impl::HeldStepScreen::screen_on_the_clock(int j, bool with_end) {
    const double g0 = g_at(0, j);
    if (!std::isfinite(g0))
        return;
    if (g0 != 0.0 && roots_.is_wrong_side(j, g0)) {
        from_the_wrong_side(j, with_end);
        return;
    }
    const double side = g0 > 0.0 ? 1.0 : g0 < 0.0 ? -1.0 : 0.0;
    if (side != 0.0 && !roots_.is_crossing_root(j, -side))
        return;
    // The search is along the run's times, and what it finds is one of them.
    const double to = run_time(t_b_);
    const double narrowest = std::max(
        root_tol_, held::kHeldRootTolUlps * std::numeric_limits<double>::epsilon() * std::fabs(to));
    auto found = clock_.first(j, run_time(t_a_), to, side, narrowest);
    for (int p = 1; p <= last_ && !(found && found->t <= run_time(t_at(p))); ++p)
        if (clock_.is_off(j, side, g_at(p, j)))
            found = clock_.between(j, run_time(t_at(p - 1)), g_at(p - 1, j), run_time(t_at(p)),
                                   g_at(p, j), side, narrowest);
    evaluated_at_ = std::numeric_limits<double>::quiet_NaN();
    if (!found)
        return;
    const double at = solver_.data.clock.own(found->t);
    if (at >= t_b_ - 2.0 * root_tol_ && !with_end && !(side != 0.0 && flat_at_the_end(j)))
        return;
    add(j, at, side != 0.0 ? (side > 0.0 ? -1 : +1) : found->g > 0.0 ? +1 : -1);
}

// A surface that jumps, whose function comes down to `g_min` at `t_min` and does not
// cross: a hit where that is zero to within the tolerance, and the run turns there rather
// than passing on its way. A run with columns has no answer at such a graze; a plain run
// needs none.
void CvodeSimulator::Impl::HeldStepScreen::near_miss(int j, double t_min, double g_min) {
    if (sens_ == nullptr)
        return;
    int surface = -1, boundary = 0;
    roots_.decode_cvode_slot(j, surface, boundary);
    if (surface < 0 || boundary != 0)
        return;
    const HeldRoot &root = roots_.plan->roots[static_cast<std::size_t>(surface)];
    if (!root.has_jump || !root.reads_state)
        return;
    // Most often at the end of the stretch, as for the surfaces before this one.
    const bool evaluated = t_min == evaluated_at_;
    const double *x = evaluated ? N_VGetArrayPointer(dky_) : state_at(t_min);
    if (x == nullptr)
        return;
    if (!evaluated)
        impl_.restore_nominal_params(*sens_);
    std::vector<int> species;
    std::vector<double> gx;
    double gt = 0.0;
    held_eval_root_grad(impl_.model, &roots_, surface, run_time(t_min), x, species, gx, gt,
                        evaluated);
    if (root.grad_complete)
        evaluated_at_ = t_min;
    const double tol_g = held_root_tol_g(root, solver_.tolerances(), x, species, gx);
    if (!(tol_g > 0.0) || std::fabs(g_min) > held::kHeldRestBand * tol_g)
        return;
    evaluated_at_ = std::numeric_limits<double>::quiet_NaN();
    const auto n = static_cast<std::size_t>(n_);
    std::vector<double> f(n, 0.0);
    derivs_as_stepped(solver_.data, run_time(t_min), x, f.data());
    crossing::Sum rate;
    rate.value = gt;
    rate.scale = std::fabs(gt);
    if (gt != 0.0)
        ++rate.terms;
    for (std::size_t k = 0; k < species.size(); ++k) {
        const double term = gx[k] * f[static_cast<std::size_t>(species[k])];
        rate.value += term;
        rate.scale += std::fabs(term);
        if (term != 0.0)
            ++rate.terms;
    }
    if (!std::isfinite(rate.value))
        return;
    RootHit graze;
    graze.surface = surface;
    graze.boundary = boundary;
    graze.grazing_near_miss = true;
    if (crossing::zero_to_within_rounding(rate)) {
        found_.push_back({t_min, graze});
        return;
    }
    // The function's rate a little before and after, along the flow.
    const double dt =
        std::min(std::max(root_tol_, 0.1 * (t_b_ - t_a_)),
                 std::max(root_tol_, held::kHeldRestBand * (tol_g / std::fabs(rate.value))));
    const auto rate_beside = [&](double way) {
        const double t = run_time(t_min + way * dt);
        std::vector<double> xs(n), fs(n, 0.0), gxs;
        std::vector<int> sp;
        for (std::size_t i = 0; i < n; ++i)
            xs[i] = x[i] + way * dt * f[i];
        derivs_as_stepped(solver_.data, t, xs.data(), fs.data());
        double sum = 0.0;
        held_eval_root_grad(impl_.model, &roots_, surface, t, xs.data(), sp, gxs, sum);
        for (std::size_t k = 0; k < sp.size(); ++k)
            sum += gxs[k] * fs[static_cast<std::size_t>(sp[k])];
        return sum;
    };
    const double before = rate_beside(-1.0);
    const double after = rate_beside(+1.0);
    if (std::isfinite(before) && std::isfinite(after) &&
        (before * after <= 0.0 ||
         std::fabs(rate.value) <= 0.5 * std::max(std::fabs(before), std::fabs(after))))
        found_.push_back({t_min, graze});
}

// A root CVODES reports is left out where it re-crosses onto the side the branch already
// holds, as after a restart one double short of the surface (BIOMD0000000696's
// |x9 - 9000| > 1e-15, where one double is far more than 1e-15). So is one of a function that
// is on its surface to rounding from the start of the stretch to the end of the step.
std::vector<RootHit> CvodeSimulator::Impl::HeldStepScreen::cvodes_roots(double t_end,
                                                                        const double *x_end) {
    CVodeGetRootInfo(solver_.mem, rootsfound_.data());
    std::vector<RootHit> hits;
    const auto stood_on_it = [&](int j) {
        const auto uj = static_cast<std::size_t>(j);
        const double ends = std::max(std::fabs(g_start_[uj]), std::fabs(g_end_[uj]));
        if (!(ends <= rounding_of(j, t_end)))
            return false;
        eval(t_end, x_end, g_tmp_);
        return on_it_from(t_a_, t_end, j, std::max(ends, std::fabs(g_tmp_[uj])));
    };
    for (int j = 0; j < m_; ++j) {
        const int dir = rootsfound_[static_cast<std::size_t>(j)];
        if (dir == 0 || !roots_.is_crossing_root(j, static_cast<double>(dir)))
            continue;
        RootHit hit;
        roots_.decode_cvode_slot(j, hit.surface, hit.boundary);
        hit.event_idx = roots_.decode_event_idx(j);
        hit.direction = dir;
        if (hit.event_idx >= 0 || (hit.surface >= 0 && !stood_on_it(j)))
            hits.push_back(hit);
    }
    return hits;
}

// CVODES reports a root up to its tolerance late. One that reads the time alone is moved to
// the first double past it (contract D11).
double CvodeSimulator::Impl::HeldStepScreen::exact_time(double t_from, double t_root,
                                                        double root_tol) {
    double t = t_root;
    const double lo = std::max(t_from, t_root - 2.0 * root_tol);
    for (int j = 0; j < m_; ++j) {
        const auto uj = static_cast<std::size_t>(j);
        if (rootsfound_[uj] == 0 || !roots_.reads_time_alone(j) || !(lo < t) || !eval_at(lo))
            continue;
        const double g_lo = g_tmp_[uj];
        const double g_hi = g_end_[uj];
        if (g_lo == 0.0 && roots_.is_wrong_side(j, g_hi))
            t = std::min(t, bisect_parked_exit(j, lo, t_root));
        else if (g_lo * g_hi < 0.0 || (g_hi == 0.0 && g_lo != 0.0))
            t = std::min(t, bisect_sign(j, lo, t_root, g_lo));
    }
    return t;
}

void CvodeSimulator::Impl::HeldStepScreen::add_coincident(std::vector<RootHit> &hits,
                                                          const Found &screened, double t_root,
                                                          double t_b, double root_tol) {
    if (sens_ != nullptr && screened.any() && screened.t <= t_root + root_tol)
        for (const RootHit &hit : screened.hits)
            if (!holds(hits, hit))
                hits.push_back(hit);
    const double t_hi = std::min(t_b, t_root + root_tol);
    if (!(t_hi > t_root) || !eval_at(t_hi))
        return;
    for (int j = 0; j < m_; ++j) {
        const double g0 = g_end_[static_cast<std::size_t>(j)];
        const double g1 = g_tmp_[static_cast<std::size_t>(j)];
        if (rootsfound_[static_cast<std::size_t>(j)] != 0 || !std::isfinite(g0) ||
            !std::isfinite(g1) || !((g0 < 0.0 && g1 >= 0.0) || (g0 > 0.0 && g1 <= 0.0)))
            continue;
        RootHit hit;
        hit.direction = g1 >= g0 ? +1 : -1;
        if (!roots_.is_crossing_root(j, static_cast<double>(hit.direction)))
            continue;
        roots_.decode_cvode_slot(j, hit.surface, hit.boundary);
        hit.event_idx = roots_.decode_event_idx(j);
        if ((hit.surface >= 0 || hit.event_idx >= 0) && !holds(hits, hit))
            hits.push_back(hit);
    }
}

} // namespace bngsim
