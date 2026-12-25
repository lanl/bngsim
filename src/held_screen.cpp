// The screen of a held run's steps (held_screen.hpp).

#include "held_screen.hpp"

#include "held_engine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace bngsim {

namespace {

// Whether the values `g`, evenly spaced, go up and down more than every other one of them does, by
// more than their roundoff.
bool turns_faster(const std::vector<double> &g) {
    double all = 0.0;
    double coarse = 0.0;
    double sizes = 0.0;
    for (std::size_t p = 2; p < g.size(); p += 2) {
        all += std::fabs(g[p] - g[p - 1]) + std::fabs(g[p - 1] - g[p - 2]);
        coarse += std::fabs(g[p] - g[p - 2]);
        sizes += std::fabs(g[p]);
    }
    const double roundoff = 8.0 * std::numeric_limits<double>::epsilon() * sizes;
    return all > held::kHeldClockSettled * coarse + roundoff;
}

bool holds(const std::vector<RootHit> &hits, const RootHit &one) {
    return std::any_of(hits.begin(), hits.end(), [&](const RootHit &h) {
        return h.surface == one.surface && h.boundary == one.boundary &&
               h.event_idx == one.event_idx;
    });
}

} // namespace

CvodeSimulator::Impl::HeldStepScreen::HeldStepScreen(Impl &impl, const HeldSolver &solver,
                                                     HeldRootRuntime &roots,
                                                     const SensitivityState *sens)
    : impl_(impl), solver_(solver), roots_(roots), sens_(sens), n_(impl.model.n_species()),
      m_(roots.n_cvode_roots), dky_(N_VNew_Serial(static_cast<sunindextype>(n_), solver.ctx)),
      g_start_(static_cast<std::size_t>(m_), 0.0), g_end_(static_cast<std::size_t>(m_), 0.0),
      g_tmp_(static_cast<std::size_t>(m_), 0.0), rootsfound_(static_cast<std::size_t>(m_), 0) {}

// CVODES' own differencing moves a parameter to read a column's right-hand side, so a run
// with columns puts the parameters back first.
void CvodeSimulator::Impl::HeldStepScreen::eval(double t, const double *x,
                                                std::vector<double> &out) {
    evaluated_at_ = std::numeric_limits<double>::quiet_NaN();
    if (sens_ != nullptr)
        impl_.restore_nominal_params(*sens_);
    roots_.eval_all_cvode(impl_.model, t, x, out.data());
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
    roots_.eval_all_from_read_species(impl_.model, t, x_read_.data(), g_tmp_.data());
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
    if (hit.surface >= 0 || hit.event_idx >= 0)
        found_.push_back({t, hit});
}

// Every function at the points of the stretch. A stretch of a few doubles has fewer points,
// so that no bracket between two of them is empty.
void CvodeSimulator::Impl::HeldStepScreen::sample() {
    const int n_pts = held::kHeldScreenPoints;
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

double CvodeSimulator::Impl::HeldStepScreen::value_at(int j, double t) {
    if (on_polynomials_)
        eval_on_polynomials(t);
    else if (!eval_at(t))
        return std::numeric_limits<double>::quiet_NaN();
    return g_tmp_[static_cast<std::size_t>(j)];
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

// Function `j` reads the time alone. Its first crossing is looked for between the start of the
// stretch and the earliest one known, until a look finds none earlier: however many there are, a
// look has only to come upon one of them.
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
    const auto left = [&](double g) {
        return side != 0.0 ? g * side <= 0.0 : roots_.is_wrong_side(j, g);
    };
    const double g_end = g_at(last_, j);
    std::optional<Dip> first = look_on_the_clock(j, side, t_b_, g_end);
    if (!first && left(g_end) && (with_end || (side != 0.0 && flat_at_the_end(j))))
        first = Dip{t_a_, t_b_, g_end};
    if (!first)
        return;
    while (std::optional<Dip> earlier = look_on_the_clock(j, side, first->t, first->g))
        first = earlier;
    if (side != 0.0)
        add(j, bisect_sign(j, first->from, first->t, g0), side > 0.0 ? -1 : +1);
    else
        add(j, bisect_parked_exit(j, first->from, first->t), first->g > 0.0 ? +1 : -1);
}

// Where function `j`, on `side` at the start of the stretch, is first seen off it before `end`,
// where it reads `g_end`. The points double until the function goes up and down no more over them
// than over every other one, so that it is seen as it is and not as one that turns more slowly.
// Where a point is off `side`, that is enough: the next look is between the start and there.
std::optional<CvodeSimulator::Impl::HeldStepScreen::Dip>
CvodeSimulator::Impl::HeldStepScreen::look_on_the_clock(int j, double side, double end,
                                                        double g_end) {
    const auto time = [&](std::size_t p, std::size_t cells) {
        return t_a_ + (end - t_a_) * (static_cast<double>(p) / static_cast<double>(cells));
    };
    if (!(t_a_ < time(1, held::kHeldClockCells)))
        return std::nullopt; // the stretch is a few doubles long
    std::vector<double> &g = on_the_clock_;
    std::size_t cells = held::kHeldClockCells;
    g.assign(cells + 1, g_end);
    g.front() = g_at(0, j);
    for (std::size_t p = 1; p < cells; ++p)
        g[p] = value_at(j, time(p, cells));
    while (true) {
        for (std::size_t p = 1; p < cells && time(p, cells) < end; ++p)
            if (side != 0.0 ? g[p] * side <= 0.0 : roots_.is_wrong_side(j, g[p]))
                return Dip{time(p - 1, cells), time(p, cells), g[p]};
        if (cells >= held::kHeldClockMostCells || !turns_faster(g))
            break;
        std::vector<double> finer(2 * cells + 1);
        for (std::size_t p = 0; p <= cells; ++p)
            finer[2 * p] = g[p];
        cells *= 2;
        for (std::size_t p = 1; p < cells; p += 2)
            finer[p] = value_at(j, time(p, cells));
        g = std::move(finer);
    }
    for (std::size_t p = 1; side != 0.0 && p < cells; ++p)
        if (g[p] * side < g[p - 1] * side && g[p] * side <= g[p + 1] * side) {
            const Dip dip = descend(j, side, time(p - 1, cells), time(p + 1, cells));
            if (dip.crosses() && dip.t < end)
                return Dip{dip.from, dip.t, dip.g * side};
        }
    return std::nullopt;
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
    held_eval_root_grad(impl_.model, &roots_, surface, t_min, x, species, gx, gt, evaluated);
    if (root.grad_complete)
        evaluated_at_ = t_min;
    const double tol_g =
        held_root_tol_g(root, solver_.rtol, solver_.atol, solver_.atol_v, x, species, gx);
    if (!(tol_g > 0.0) || std::fabs(g_min) > held::kHeldRestBand * tol_g)
        return;
    evaluated_at_ = std::numeric_limits<double>::quiet_NaN();
    const auto n = static_cast<std::size_t>(n_);
    std::vector<double> f(n, 0.0);
    impl_.model.compute_derivs(t_min, x, f.data());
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
        const double t = t_min + way * dt;
        std::vector<double> xs(n), fs(n, 0.0), gxs;
        std::vector<int> sp;
        for (std::size_t i = 0; i < n; ++i)
            xs[i] = x[i] + way * dt * f[i];
        impl_.model.compute_derivs(t, xs.data(), fs.data());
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
// |x9 - 9000| > 1e-15, where one double is far more than 1e-15).
std::vector<RootHit> CvodeSimulator::Impl::HeldStepScreen::cvodes_roots() {
    CVodeGetRootInfo(solver_.mem, rootsfound_.data());
    std::vector<RootHit> hits;
    for (int j = 0; j < m_; ++j) {
        const int dir = rootsfound_[static_cast<std::size_t>(j)];
        if (dir == 0 || !roots_.is_crossing_root(j, static_cast<double>(dir)))
            continue;
        RootHit hit;
        roots_.decode_cvode_slot(j, hit.surface, hit.boundary);
        hit.event_idx = roots_.decode_event_idx(j);
        hit.direction = dir;
        if (hit.surface >= 0 || hit.event_idx >= 0)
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
