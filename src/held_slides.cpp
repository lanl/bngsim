// The surfaces a held run slides along. See held_slides.hpp.

#include "held_slides.hpp"

#include "held_surfaces.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace bngsim {

namespace {

// Solves the k by k system `m` (row by row) for `b`, in place, by elimination with pivots. False
// where it has no answer. `determinant`, where given, gets the system's.
bool solve_small(std::vector<double> m, std::vector<double> &b, std::size_t k,
                 double *determinant = nullptr) {
    double det = 1.0;
    for (std::size_t c = 0; c < k; ++c) {
        std::size_t pivot = c;
        for (std::size_t r = c + 1; r < k; ++r)
            if (std::fabs(m[r * k + c]) > std::fabs(m[pivot * k + c]))
                pivot = r;
        const double at = m[pivot * k + c];
        det *= pivot == c ? at : -at;
        if (at == 0.0 || !std::isfinite(at)) {
            if (determinant != nullptr)
                *determinant = at == 0.0 ? 0.0 : std::numeric_limits<double>::quiet_NaN();
            return false;
        }
        if (pivot != c) {
            for (std::size_t j = 0; j < k; ++j)
                std::swap(m[c * k + j], m[pivot * k + j]);
            std::swap(b[c], b[pivot]);
        }
        for (std::size_t r = c + 1; r < k; ++r) {
            const double by = m[r * k + c] / at;
            for (std::size_t j = c; j < k; ++j)
                m[r * k + j] -= by * m[c * k + j];
            b[r] -= by * b[c];
        }
    }
    for (std::size_t c = k; c-- > 0;) {
        for (std::size_t j = c + 1; j < k; ++j)
            b[c] -= m[c * k + j] * b[j];
        b[c] /= m[c * k + c];
    }
    if (determinant != nullptr)
        *determinant = det;
    return held::all_finite(b);
}

// Whether every principal minor of `m` over the rows `of` is positive.
bool minors_are_positive(const std::vector<double> &m, std::size_t k,
                         const std::vector<std::size_t> &of) {
    for (std::size_t subset = 1; subset < (std::size_t{1} << of.size()); ++subset) {
        std::vector<std::size_t> in;
        for (std::size_t i = 0; i < of.size(); ++i)
            if ((subset >> i & 1U) != 0)
                in.push_back(of[i]);
        std::vector<double> minor;
        for (const std::size_t r : in)
            for (const std::size_t c : in)
                minor.push_back(m[r * k + c]);
        std::vector<double> none(in.size(), 0.0);
        double det = 0.0;
        solve_small(std::move(minor), none, in.size(), &det);
        if (!(det > 0.0))
            return false;
    }
    return true;
}

// Whether the slides hold together, each kept on its surface whatever the others do: every
// principal minor of `m` is positive (a P-matrix). A minor is the product of those of the groups
// of rows that move each other, round a loop, so each group is asked by itself: a run can slide
// along many surfaces at once, of which few do.
bool holds_together(const std::vector<double> &m, std::size_t k) {
    std::vector<char> moves(k * k);
    for (std::size_t i = 0; i < k * k; ++i)
        moves[i] = m[i] != 0.0 ? 1 : 0;
    for (std::size_t by = 0; by < k; ++by)
        for (std::size_t r = 0; r < k; ++r)
            for (std::size_t c = 0; moves[r * k + by] != 0 && c < k; ++c)
                moves[r * k + c] |= moves[by * k + c];
    std::vector<char> asked(k, 0);
    for (std::size_t first = 0; first < k; ++first) {
        if (asked[first] != 0)
            continue;
        std::vector<std::size_t> group;
        for (std::size_t r = first; r < k; ++r)
            if (r == first || (moves[first * k + r] != 0 && moves[r * k + first] != 0)) {
                group.push_back(r);
                asked[r] = 1;
            }
        if (!minors_are_positive(m, k, group))
            return false;
    }
    return true;
}

} // namespace

HeldSlides::HeldSlides(NetworkModel &model, const HeldSolver &solver, const HeldRootRuntime &roots,
                       const std::vector<double> &branches, SlidTriggers::Compile compile)
    : model_(model), solver_(solver), roots_(roots), branches_(branches),
      n_(static_cast<std::size_t>(model.n_species())),
      triggers_(model, solver, roots, std::move(compile)),
      view_(N_VNewEmpty_Serial(static_cast<sunindextype>(n_), solver.ctx)) {}

HeldSlides::~HeldSlides() { release_solver(); }

// ─── The slides ─────────────────────────────────────────────────────────────

const HeldSlides::Slide *HeldSlides::find(int surface) const {
    for (const Slide &slide : slides_)
        for (const Member &m : slide)
            if (m.surface == surface)
                return &slide;
    return nullptr;
}

double HeldSlides::boundary(int surface) const {
    for (const Slide &slide : slides_)
        for (const Member &m : slide)
            if (m.surface == surface)
                return m.boundary;
    throw std::logic_error("run_held: the run does not slide along surface " +
                           std::to_string(surface));
}

int HeldSlides::lead(int surface) const {
    const Slide *slide = find(surface);
    return slide != nullptr ? slide->front().surface : -1;
}

HeldSlides::Member HeldSlides::member(double t, const double *x, int surface, double boundary,
                                      int way) const {
    Member m;
    m.surface = surface;
    m.boundary = boundary;
    m.way = way;
    const std::vector<HeldRootSlot> &slots = root(surface).slots;
    m.below.resize(slots.size());
    m.on.resize(slots.size());
    m.above.resize(slots.size());
    for (std::size_t j = 0; j < slots.size(); ++j) {
        const double scale =
            held_eval_roundn_scale(model_, &roots_, surface, static_cast<int>(j), t, x);
        held::slot_values_at_boundary(slots[j], boundary, scale, m.below[j], m.on[j], m.above[j]);
    }
    if (way < 0)
        std::swap(m.below, m.above);
    return m;
}

// Whether a surface's place moves with a switch of `slide`: no weight stands for that.
bool HeldSlides::reads_a_slot_of(const Slide &slide) const {
    for (const HeldRoot &r : roots_.plan->roots)
        for (const Member &m : slide)
            for (const HeldRootSlot &sl : root(m.surface).slots)
                if (std::find(r.reads_slots.begin(), r.reads_slots.end(), sl.slot) !=
                    r.reads_slots.end())
                    return true;
    return false;
}

bool HeldSlides::begin(double t, const double *x, int surface, double boundary,
                       std::vector<HeldFlip> &as_written) {
    if (!root(surface).grad_complete)
        return false;
    Slide slide{member(t, x, surface, boundary, 1)};
    for (int r = 0; r < static_cast<int>(roots_.plan->roots.size()); ++r) {
        int way = 1;
        double at = 0.0;
        if (r == surface || on(r) || !held_same_surface(model_, roots_, t, x, surface, r, way) ||
            !held::nearest_surface(root(r), held_eval_root(model_, &roots_, r, t, x), at))
            continue;
        slide.push_back(member(t, x, r, at, way));
    }
    if (reads_a_slot_of(slide))
        return false;
    for (const Member &m : slide) {
        const std::vector<HeldRootSlot> &slots = root(m.surface).slots;
        for (std::size_t j = 0; j < slots.size(); ++j)
            as_written.push_back(HeldFlip{slots[j].slot, m.on[j], slots[j].in_rhs, {}, {}});
    }
    slides_.push_back(std::move(slide));
    corners_of_.clear();
    if (triggers_.any_to_read()) {
        const std::vector<double> on = held_put_on_surface(model_, roots_, t, x, surface, boundary);
        triggers_.begin(t, on.data(), surface, boundary, those_moving(t, x));
    }
    return true;
}

// The species some corner's flow moves.
std::vector<char> HeldSlides::those_moving(double t, const double *x) {
    read_flows(t, x);
    std::vector<char> moves(n_, 0);
    for (std::size_t c = 0; c <= slides_.size(); ++c)
        for (std::size_t i = 0; i < n_; ++i)
            moves[i] |= N_VGetArrayPointer(f_[c])[i] != 0.0 ? 1 : 0;
    return moves;
}

bool HeldSlides::go_on(double t, const double *x, const NetworkModel::EventCarry &carry,
                       std::vector<HeldFlip> &as_written) {
    for (const NetworkModel::CarriedSlide &slide : carry.slides) {
        const int surface = roots_.surface_of(slide.surface);
        if (surface >= 0 && !on(surface))
            begin(t, x, surface, slide.boundary, as_written);
    }
    triggers_.take(carry);
    return any();
}

void HeldSlides::leave_to_the_next(NetworkModel::EventCarry &carry) const {
    for (const Slide &slide : slides_)
        carry.slides.push_back({roots_.text_of(slide.front().surface), slide.front().boundary});
    carry.sides = triggers_.sides();
}

void HeldSlides::end(int surface) {
    const Slide *slide = find(surface);
    if (slide == nullptr)
        return;
    ended_.push_back({*slide, 0});
    slides_.erase(slides_.begin() + (slide - slides_.data()));
    corners_of_.clear();
}

bool HeldSlides::within_tolerance(double t, const double *x, int surface) {
    HeldNormal at;
    read_normal(t, x, surface, boundary(surface), at);
    double size = std::fabs(at.gt * t) + std::fabs(boundary(surface));
    double speed = std::fabs(at.gt);
    std::vector<double> f(n_);
    flows(t, x, f.data());
    for (std::size_t k = 0; k < at.species.size(); ++k) {
        const auto i = static_cast<std::size_t>(at.species[k]);
        size += std::fabs(at.gx[k] * x[i]);
        if (std::isfinite(f[i])) // an event may have left the slide no flow
            speed += std::fabs(at.gx[k] * f[i]);
    }
    const double band =
        held::kHeldRestBand * held_root_tol_g(root(surface), solver_.rtol, solver_.atol,
                                              solver_.atol_v, x, at.species, at.gx) +
        held::kHeldRootTolUlps * std::numeric_limits<double>::epsilon() *
            (size + speed * std::fabs(t));
    return std::fabs(at.g) <= band;
}

int HeldSlides::side_left_for(double t, const double *x, int surface) {
    read_flows(t, x);
    if (!weigh(t, x))
        return 0;
    const Slide *slide = find(surface);
    if (slide == nullptr)
        return 0;
    const double weight = weights_[static_cast<std::size_t>(slide - slides_.data())];
    if (weight > 0.1 && weight < 0.9)
        return 0;
    int side = weight < 0.5 ? -1 : 1;
    for (const Member &m : *slide)
        if (m.surface == surface)
            side *= m.way;
    return side;
}

bool HeldSlides::holds(double t, const double *x) {
    read_flows(t, x);
    static constexpr double edge = 1e-12; // static: MSVC would have the lambda capture it
    return weigh(t, x) &&
           std::all_of(weights_.begin(), weights_.end(),
                       [](double w) { return w > edge && w < 1.0 - edge; }) &&
           holds_together(A_, slides_.size());
}

// ─── Where a slide ends ─────────────────────────────────────────────────────

void HeldSlides::leaves(int surface, int side) {
    for (Ended &ended : ended_)
        for (const Member &m : ended.slide)
            if (m.surface == surface)
                ended.side = side * m.way;
}

bool HeldSlides::put_on_sides(double t, double *x) {
    bool moved = false;
    for (const Ended &ended : std::exchange(ended_, {})) {
        if (on(ended.slide.front().surface))
            continue; // it slides on
        const auto flow = [&] {
            std::vector<double> f(n_);
            flows(t, x, f.data());
            return f;
        };
        triggers_.end(t, x, ended.slide.front().surface, ended.side, flow);
        // Where the two sides' flows are the same now, as with a controller that a schedule has
        // switched off, the difference of them leads nowhere, and the flow takes the state off.
        if (ended.side != 0 && least_on_side(t, x, ended.slide, ended.side) < 0.0)
            moved = put_on_side(t, x, ended, jump_across(t, x, ended.slide)) ||
                    put_on_side(t, x, ended, flow()) || moved;
    }
    return moved;
}

void HeldSlides::comes_to(double t, const double *x, int surface) {
    double boundary = 0.0;
    if (on(surface) || !triggers_.any() ||
        !held::nearest_surface(root(surface), held_eval_root(model_, &roots_, surface, t, x),
                               boundary))
        return;
    const Member at = member(t, x, surface, boundary, 1);
    const std::vector<HeldRootSlot> &slots = root(surface).slots;
    const auto stands = [&](const std::vector<double> &values) {
        for (std::size_t s = 0; s < slots.size(); ++s)
            if (!held::same_value(branches_[static_cast<std::size_t>(slots[s].slot)], values[s]))
                return false;
        return true;
    };
    triggers_.come_to(t, x, surface, stands(at.above) ? 1 : (stands(at.below) ? -1 : 0));
}

// A slide leaves the state as far off its surface as project() lets it be, on either side. Read as
// it stands on the wrong one, a switch or an event would turn there, and turn back as the state
// goes on. It is moved as project() moves it, along `way`. False where that does not take it there.
bool HeldSlides::put_on_side(double t, double *x, const Ended &ended,
                             const std::vector<double> &way) {
    const Member &first = ended.slide.front();
    HeldNormal at;
    read_normal(t, x, first.surface, first.boundary, at);
    const double speed = at.along(way.data());
    double past = std::numeric_limits<double>::epsilon() * at.size(t, x, first.boundary);
    std::vector<double> there(x, x + n_);
    for (int tries = 0; speed != 0.0 && tries < 20; ++tries, past *= 2.0) {
        const double by = (ended.side * past - at.g) / speed;
        for (std::size_t i = 0; i < n_; ++i)
            there[i] = x[i] + by * way[i];
        if (held::all_finite(there) &&
            least_on_side(t, there.data(), ended.slide, ended.side) > 0.0) {
            std::copy(there.begin(), there.end(), x);
            return true;
        }
    }
    return false;
}

double HeldSlides::least_on_side(double t, const double *x, const Slide &slide, int side) {
    double least = std::numeric_limits<double>::infinity();
    for (const Member &m : slide) {
        const double g = held_eval_root(model_, &roots_, m.surface, t, x) - m.boundary;
        least = std::min({least, side * m.way * g, triggers_.least_on_side(t, x, m.surface)});
    }
    return least;
}

std::vector<double> HeldSlides::jump_across(double t, const double *x, const Slide &slide) {
    const auto flows_on = [&](const std::vector<double> Member::*side) {
        std::vector<double> full = branches_;
        for (const Member &m : slide)
            for (std::size_t s = 0; s < (m.*side).size(); ++s)
                full[static_cast<std::size_t>(root(m.surface).slots[s].slot)] = (m.*side)[s];
        model_.set_branch_values(full);
        bool rhs = false;
        held_update_dependents(model_, &roots_, full, t, x, rhs);
        std::vector<double> f(n_);
        model_.compute_derivs(t, x, f.data());
        return f;
    };
    std::vector<double> jump = flows_on(&Member::above);
    const std::vector<double> below = flows_on(&Member::below);
    model_.set_branch_values(branches_);
    for (std::size_t i = 0; i < n_; ++i)
        jump[i] -= below[i];
    return jump;
}

// ─── The corners ────────────────────────────────────────────────────────────

void HeldSlides::find_corners(double t, const double *x) {
    if (!corners_of_.empty() && corners_of_ == branches_)
        return;
    const std::size_t k = slides_.size();
    joint_ = joint_sets(k);
    const std::size_t n_corners = k + 1 + joint_.size();
    const auto is_above = [&](std::size_t c, std::size_t j) {
        if (c <= k)
            return c == j + 1;
        const std::vector<std::size_t> &above = joint_[c - k - 1];
        return std::find(above.begin(), above.end(), j) != above.end();
    };
    std::vector<std::vector<double>> full(n_corners, branches_);
    for (std::size_t c = 0; c < n_corners; ++c) {
        for (std::size_t j = 0; j < k; ++j)
            for (const Member &m : slides_[j]) {
                const std::vector<HeldRootSlot> &slots = root(m.surface).slots;
                for (std::size_t s = 0; s < slots.size(); ++s)
                    full[c][static_cast<std::size_t>(slots[s].slot)] =
                        is_above(c, j) ? m.above[s] : m.below[s];
            }
        model_.set_branch_values(full[c]);
        bool rhs = false;
        held_update_dependents(model_, &roots_, full[c], t, x, rhs);
    }
    model_.set_branch_values(branches_);
    slots_.clear();
    held_.clear();
    corners_.assign(n_corners, {});
    for (std::size_t s = 0; s < branches_.size(); ++s) {
        if (std::all_of(full.begin(), full.end(), [&](const std::vector<double> &at) {
                return held::same_value(at[s], branches_[s]);
            }))
            continue;
        slots_.push_back(static_cast<int>(s));
        held_.push_back(branches_[s]);
        for (std::size_t c = 0; c < n_corners; ++c)
            corners_[c].push_back(full[c][s]);
    }
    corners_of_ = branches_;
}

// Sets the slots of `slots_` where the model and a compiled right-hand side read them.
void HeldSlides::set_slots(const std::vector<double> &values) {
    double *compiled = solver_.data.codegen_param_values;
    const std::vector<int> &params = model_.branch_parameters();
    for (std::size_t s = 0; s < slots_.size(); ++s) {
        model_.set_branch_value(slots_[s], values[s]);
        if (compiled != nullptr)
            compiled[params[static_cast<std::size_t>(slots_[s])]] = values[s];
    }
}

template <class Read>
int HeldSlides::each_corner(double t, const double *x, Read read, bool joint) {
    find_corners(t, x);
    struct PutBack {
        HeldSlides &of;
        ~PutBack() { of.set_slots(of.held_); }
    } put_back{*this};
    const std::size_t n_corners = joint ? corners_.size() : slides_.size() + 1;
    for (std::size_t c = 0; c < n_corners; ++c) {
        set_slots(corners_[c]);
        const int rc = read(c);
        if (rc != 0)
            return rc;
    }
    return 0;
}

void HeldSlides::grow(std::vector<NVectorGuard> &vectors, std::size_t n) {
    while (vectors.size() < n)
        vectors.emplace_back(N_VNew_Serial(static_cast<sunindextype>(n_), solver_.ctx));
}

N_Vector HeldSlides::view(const double *x) {
    N_VSetArrayPointer(const_cast<double *>(x), view_);
    return view_;
}

// The flows at the corners, as CVODES' right-hand side reads them.
int HeldSlides::read_flows(double t, N_Vector y, RhsBody body) {
    grow(f_, slides_.size() + 1);
    // The limit is the whole flow's, and the body gives it in place of a corner's.
    const HeldRestartLimit *limit = std::exchange(solver_.data.held_restart_limit, nullptr);
    struct PutBack {
        CvodeUserData &data;
        const HeldRestartLimit *limit;
        ~PutBack() { data.held_restart_limit = limit; }
    } put_back{solver_.data, limit};
    return each_corner(t, N_VGetArrayPointer(y),
                       [&](std::size_t c) { return body(t, y, f_[c], &solver_.data); });
}

// The same, interpreted.
void HeldSlides::read_flows(double t, const double *x) {
    grow(f_, slides_.size() + 1);
    each_corner(t, x, [&](std::size_t c) {
        model_.compute_derivs(t, x, N_VGetArrayPointer(f_[c]));
        return 0;
    });
}

// The weights at (t, x), where read_flows() read the corners. False where there are none.
bool HeldSlides::weigh(double t, const double *x) {
    const std::size_t k = slides_.size();
    normals_.resize(k);
    A_.assign(k * k, 0.0);
    weights_.assign(k, 0.0);
    const double *f0 = N_VGetArrayPointer(f_[0]);
    for (std::size_t i = 0; i < k; ++i) {
        const Member &first = slides_[i].front();
        read_normal(t, x, first.surface, first.boundary, normals_[i]);
        const double below = normals_[i].along(f0) + normals_[i].gt;
        weights_[i] = below;
        for (std::size_t j = 0; j < k; ++j)
            A_[i * k + j] =
                below - (normals_[i].along(N_VGetArrayPointer(f_[j + 1])) + normals_[i].gt);
    }
    return solve_small(A_, weights_, k);
}

double HeldSlides::weight_of_corner(std::size_t c) const {
    if (c > 0)
        return weights_[c - 1];
    double rest = 1.0;
    for (const double w : weights_)
        rest -= w;
    return rest;
}

void HeldSlides::blend(N_Vector out) const {
    double *f = N_VGetArrayPointer(out);
    const double *f0 = N_VGetArrayPointer(f_[0]);
    std::copy(f0, f0 + n_, f);
    for (std::size_t j = 0; j < weights_.size(); ++j) {
        const double *fj = N_VGetArrayPointer(f_[j + 1]);
        for (std::size_t i = 0; i < n_; ++i)
            f[i] += weights_[j] * (fj[i] - f0[i]);
    }
}

// ─── The flows ──────────────────────────────────────────────────────────────

void HeldSlides::flows(double t, const double *x, double *f) {
    read_flows(t, x);
    if (weigh(t, x))
        blend(view(f));
    else
        std::fill(f, f + n_, std::numeric_limits<double>::quiet_NaN());
}

void HeldSlides::flows_with_scale(double t, const double *x, const ReadFlows &read, double *f,
                                  double *scale, std::size_t *terms) {
    grow(f_, slides_.size() + 1);
    std::vector<std::vector<double>> scales(slides_.size() + 1, std::vector<double>(n_, 0.0));
    std::vector<std::size_t> terms_here(n_, 0);
    std::fill(terms, terms + n_, std::size_t{0});
    each_corner(t, x, [&](std::size_t c) {
        read(N_VGetArrayPointer(f_[c]), scales[c].data(), terms_here.data());
        for (std::size_t i = 0; i < n_; ++i)
            terms[i] += terms_here[i];
        return 0;
    });
    if (!weigh(t, x)) {
        std::fill(f, f + n_, std::numeric_limits<double>::quiet_NaN());
        std::fill(scale, scale + n_, std::numeric_limits<double>::quiet_NaN());
        return;
    }
    blend(view(f));
    for (std::size_t i = 0; i < n_; ++i) {
        scale[i] = 0.0;
        for (std::size_t c = 0; c < scales.size(); ++c)
            scale[i] += std::fabs(weight_of_corner(c)) * scales[c][i];
    }
}

const double *HeldSlides::outputs(double t, const double *x, std::size_t n,
                                  const std::function<const double *()> &read) {
    find_corners(t, x);
    std::vector<std::vector<double>> values(corners_.size());
    const int rc = each_corner(
        t, x,
        [&](std::size_t c) {
            const double *at = read();
            if (at == nullptr)
                return 1;
            values[c].assign(at, at + n);
            return 0;
        },
        /*joint=*/true);
    if (rc != 0)
        return nullptr;
    std::vector<double> value(values.size());
    for (std::size_t i = 0; !joint_.empty() && i < n; ++i) {
        double size = 0.0;
        for (std::size_t c = 0; c < values.size(); ++c) {
            value[c] = values[c][i];
            size = std::max(size, std::fabs(value[c]));
        }
        if (const std::vector<std::size_t> *slides = joint_in(value, size))
            refuse_joint(t, "the value of function '" + model_.functions()[i].name + "'", *slides);
    }
    read_flows(t, x);
    if (!weigh(t, x))
        return nullptr;
    outputs_ = values[0];
    for (std::size_t j = 0; j < weights_.size(); ++j)
        for (std::size_t i = 0; i < n; ++i)
            if (values[j + 1][i] != values[0][i])
                outputs_[i] += weights_[j] * (values[j + 1][i] - values[0][i]);
    return outputs_.data();
}

// ─── Joint branches ─────────────────────────────────────────────────────────

// Every set of two or more of `k` slides, or, of more than held::kHeldJointEvery, those of two, all
// of them, and all but one. A rate can ask for some of them above their surfaces and for the others
// below.
std::vector<std::vector<std::size_t>> HeldSlides::joint_sets(std::size_t k) {
    std::vector<std::vector<std::size_t>> sets;
    const auto add = [&](const std::function<bool(std::size_t)> &is_in) {
        std::vector<std::size_t> set;
        for (std::size_t i = 0; i < k; ++i)
            if (is_in(i))
                set.push_back(i);
        if (set.size() > 1)
            sets.push_back(std::move(set));
    };
    if (k <= held::kHeldJointEvery) {
        for (std::size_t bits = 0; bits < (std::size_t{1} << k); ++bits)
            add([&](std::size_t i) { return (bits >> i & 1U) != 0; });
        return sets;
    }
    for (std::size_t a = 0; a < k; ++a)
        for (std::size_t b = a + 1; b < k; ++b)
            add([&](std::size_t i) { return i == a || i == b; });
    for (std::size_t out = 0; out <= k; ++out)
        add([&](std::size_t i) { return i != out; });
    return sets;
}

// A sum of terms that read one switch each moves, from the lower corner to that of several slides,
// by the sum of its moves to the corner of each. One that at most one of those switches moves by
// itself is, to the last bit, what it is at that one's corner, or else several move it together.
const std::vector<std::size_t> *HeldSlides::joint_in(const std::vector<double> &value,
                                                     double size) const {
    for (std::size_t c = 0; c < joint_.size(); ++c) {
        const double joint = value[slides_.size() + 1 + c];
        double apart = joint;
        std::size_t moves = 0;
        std::size_t moved = 0; // the last corner that differs from the lower one
        for (const std::size_t j : joint_[c]) {
            if (!held::same_value(value[j + 1], value[0])) {
                ++moves;
                moved = j + 1;
            }
            apart -= value[j + 1] - value[0];
        }
        apart -= value[0];
        if (moves <= 1 && held::same_value(joint, value[moved]))
            continue;
        if (!(std::fabs(apart) <= held::kHeldJointBand * size))
            return &joint_[c];
    }
    return nullptr;
}

void HeldSlides::refuse_a_joint_rate(double t, const double *x) {
    if (slides_.size() < 2)
        return;
    find_corners(t, x);
    std::vector<std::vector<double>> net(corners_.size(), std::vector<double>(n_));
    std::vector<std::vector<double>> gross(corners_.size(), std::vector<double>(n_));
    each_corner(
        t, x,
        [&](std::size_t c) {
            if (model_.uses_rateof())
                model_.refresh_rateof_derivs(t, x);
            model_.compute_flux_split(t, x, nullptr, net[c].data(), gross[c].data());
            return 0;
        },
        /*joint=*/true);
    std::vector<double> value(corners_.size());
    for (std::size_t i = 0; i < n_; ++i) {
        double size = 0.0;
        for (std::size_t c = 0; c < corners_.size(); ++c) {
            value[c] = net[c][i];
            size = std::max(size, std::fabs(gross[c][i]));
        }
        if (const std::vector<std::size_t> *slides = joint_in(value, size))
            refuse_joint(t, "the rate of species '" + model_.species_names()[i] + "'", *slides);
    }
}

void HeldSlides::refuse_joint(double t, const std::string &what,
                              const std::vector<std::size_t> &slides) const {
    std::vector<int> slots;
    for (const std::size_t j : slides)
        for (const Member &m : slides_[j])
            for (const HeldRootSlot &sl : root(m.surface).slots)
                slots.push_back(sl.slot);
    held_throw_slide_not_unique(t, slots, what);
}

// ─── The right-hand side and the root functions ─────────────────────────────

int HeldSlides::rhs(double t, N_Vector y, N_Vector ydot, RhsBody body) {
    const double *x = N_VGetArrayPointer(y);
    const HeldRestartLimit *limit = solver_.data.held_restart_limit;
    if (limit != nullptr && limit->matches(t, x, static_cast<int>(n_))) {
        std::copy(limit->f.begin(), limit->f.end(), N_VGetArrayPointer(ydot));
        return 0;
    }
    const int rc = read_flows(t, y, body);
    if (rc != 0)
        return rc;
    if (!weigh(t, x))
        return 1; // a shorter step may do
    blend(ydot);
    return 0;
}

// A slide ends where one side's flow stops pointing into the surface: the lesser of the speeds the
// two sides have towards it, with the other slides as they are.
void HeldSlides::root_functions(double t, const double *x, double *gout) {
    const bool read = read_flows(t, view(x), body()) == 0 && weigh(t, x);
    const std::size_t k = slides_.size();
    for (std::size_t i = 0; i < k; ++i) {
        for (const Member &m : slides_[i]) {
            const auto &entry = roots_.roots[static_cast<std::size_t>(m.surface)];
            for (int j = 0; j < entry.n_cvode_slots; ++j)
                gout[entry.cvode_offset + j] = 1.0;
        }
        const int lead = slides_[i].front().surface;
        const double speeds = A_[i * k + i]; // the two sides' together
        gout[roots_.roots[static_cast<std::size_t>(lead)].cvode_offset] =
            read ? std::min(weights_[i] * speeds, (1.0 - weights_[i]) * speeds)
                 : std::numeric_limits<double>::quiet_NaN();
    }
}

bool HeldSlides::ends_a_slide(int j) const {
    const int surface = roots_.slot_to_surface[static_cast<std::size_t>(j)];
    return std::any_of(slides_.begin(), slides_.end(), [&](const Slide &slide) {
        return slide.front().surface == surface &&
               roots_.roots[static_cast<std::size_t>(surface)].cvode_offset == j;
    });
}

bool HeldSlides::out_of_use(int j) const {
    return on(roots_.slot_to_surface[static_cast<std::size_t>(j)]) && !ends_a_slide(j);
}

// ─── What CVODES needs besides ──────────────────────────────────────────────

void HeldSlides::set_up_solver() {
    weight_gx_.clear();
    if (!any()) {
        release_solver();
        return;
    }
    if (set_up_)
        return;
    own_ops_ = solver_.ls->ops;
    ops_.ops = *own_ops_;
    ops_.ops.setup = setup_fn;
    ops_.ops.solve = solve_fn;
    ops_.slides = this;
    solver_.ls->ops = &ops_.ops;
    set_up_ = true;
    if (solver_.data.jac_fn != nullptr && CVodeSetJacFn(solver_.mem, jacobian_fn) != CV_SUCCESS)
        throw std::runtime_error("CVODES would not take a slide's Jacobian");
    if (CVodeSetProjFn(solver_.mem, project_fn) != CV_SUCCESS ||
        CVodeSetProjErrEst(solver_.mem, SUNFALSE) != CV_SUCCESS ||
        CVodeSetProjFrequency(solver_.mem, 1) != CV_SUCCESS)
        throw std::runtime_error("CVODES would not take a slide's projection");
    projects_ = true;
}

void HeldSlides::release_solver() noexcept {
    if (!set_up_)
        return;
    solver_.ls->ops = own_ops_;
    if (solver_.data.jac_fn != nullptr)
        CVodeSetJacFn(solver_.mem, solver_.data.jac_fn);
    if (projects_)
        CVodeSetProjFrequency(solver_.mem, 0);
    projects_ = false;
    set_up_ = false;
}

int HeldSlides::jacobian_fn(sunrealtype t, N_Vector y, N_Vector /*fy*/, SUNMatrix J,
                            void *user_data, N_Vector tmp1, N_Vector tmp2, N_Vector tmp3) {
    return guard_cvode_callback(user_data, [&] {
        auto *data = static_cast<CvodeUserData *>(user_data);
        return data->held_slides->jacobian(t, y, J, tmp1, tmp2, tmp3);
    });
}

namespace {

// The entries `J` stores.
std::pair<sunrealtype *, std::size_t> stored(SUNMatrix J) {
#ifdef BNGSIM_HAS_KLU
    if (SUNMatGetID(J) == SUNMATRIX_SPARSE)
        return {SUNSparseMatrix_Data(J), static_cast<std::size_t>(SUNSparseMatrix_NNZ(J))};
#endif
    return {SUNDenseMatrix_Data(J), static_cast<std::size_t>(SUNDenseMatrix_LData(J))};
}

// `out` gets J' * v.
void transpose_times(SUNMatrix J, const std::vector<double> &v, std::vector<double> &out) {
    const std::size_t n = v.size();
    out.assign(n, 0.0);
#ifdef BNGSIM_HAS_KLU
    if (SUNMatGetID(J) == SUNMATRIX_SPARSE) {
        const sunindextype *columns = SUNSparseMatrix_IndexPointers(J);
        const sunindextype *rows = SUNSparseMatrix_IndexValues(J);
        const sunrealtype *values = SUNSparseMatrix_Data(J);
        for (std::size_t c = 0; c < n; ++c)
            for (sunindextype p = columns[c]; p < columns[c + 1]; ++p)
                out[c] += values[p] * v[static_cast<std::size_t>(rows[p])];
        return;
    }
#endif
    for (std::size_t c = 0; c < n; ++c) {
        const sunrealtype *column = SUNDenseMatrix_Column(J, static_cast<sunindextype>(c));
        for (std::size_t r = 0; r < n; ++r)
            out[c] += column[r] * v[r];
    }
}

} // namespace

int HeldSlides::jacobian(double t, N_Vector y, SUNMatrix J, N_Vector tmp1, N_Vector tmp2,
                         N_Vector tmp3) {
    const double *x = N_VGetArrayPointer(y);
    int rc = read_flows(t, y, body());
    if (rc != 0)
        return rc;
    if (!weigh(t, x))
        return 1;
    const auto [values, count] = stored(J);
    matrix_.assign(count, 0.0);
    rc = each_corner(t, x, [&, values = values, count = count](std::size_t c) {
        SUNMatZero(J);
        const int failed = solver_.data.jac_fn(t, y, f_[c], J, &solver_.data, tmp1, tmp2, tmp3);
        if (failed != 0)
            return failed;
        const double weight = weight_of_corner(c);
        for (std::size_t k = 0; k < count; ++k)
            matrix_[k] += weight * values[k];
        return 0;
    });
    if (rc != 0)
        return rc;
    std::copy(matrix_.begin(), matrix_.end(), values);
    read_weight_gradients(t, y, J);
    return 0;
}

// Where the state moves, the weights move so that no residual leaves its surface: differentiating
// g_i'·f + dg_i/dt = 0 along the state, A * grad(weight) = B'·g_i + the change of g_i along the
// flow, which a difference gives.
void HeldSlides::read_weight_gradients(double t, N_Vector y, SUNMatrix J) {
    const std::size_t k = slides_.size();
    const double *x = N_VGetArrayPointer(y);
    std::vector<std::vector<double>> moves(k);
    std::vector<double> f(n_);
    blend(view(f.data()));
    sunrealtype step = 0.0;
    CVodeGetCurrentStep(solver_.mem, &step);
    const double h = 0.01 * std::fabs(static_cast<double>(step));
    std::vector<double> ahead(x, x + n_);
    for (std::size_t i = 0; i < n_; ++i)
        ahead[i] += h * f[i];
    for (std::size_t i = 0; i < k; ++i) {
        const HeldNormal &here = normals_[i];
        std::vector<double> gx(n_, 0.0);
        for (std::size_t s = 0; s < here.species.size(); ++s)
            gx[static_cast<std::size_t>(here.species[s])] += here.gx[s];
        transpose_times(J, gx, moves[i]);
        HeldNormal then;
        read_normal(t + h, ahead.data(), slides_[i].front().surface, slides_[i].front().boundary,
                    then);
        if (h == 0.0 || !held::all_finite(then.gx) || then.species != here.species)
            continue;
        for (std::size_t s = 0; s < here.species.size(); ++s)
            moves[i][static_cast<std::size_t>(here.species[s])] += (then.gx[s] - here.gx[s]) / h;
    }
    grow(jump_, k);
    weight_gx_.assign(k, std::vector<double>(n_, 0.0));
    for (std::size_t i = 0; i < k; ++i) {
        std::vector<double> column(k, 0.0); // of A's inverse
        column[i] = 1.0;
        solve_small(A_, column, k);
        for (std::size_t j = 0; j < k; ++j)
            for (std::size_t s = 0; s < n_; ++s)
                weight_gx_[j][s] += column[j] * moves[i][s];
    }
    for (std::size_t j = 0; j < k; ++j)
        N_VLinearSum(1.0, f_[j + 1], -1.0, f_[0], jump_[j]);
}

int HeldSlides::setup_fn(SUNLinearSolver ls, SUNMatrix A) {
    return reinterpret_cast<SolverOps *>(ls->ops)->slides->setup(A);
}

int HeldSlides::solve_fn(SUNLinearSolver ls, SUNMatrix A, N_Vector x, N_Vector b, sunrealtype tol) {
    return reinterpret_cast<SolverOps *>(ls->ops)->slides->solve(A, x, b, tol);
}

// CVODES asks for M = I - gamma*B, and Newton's matrix is M - gamma*jump*weight_gx'.
int HeldSlides::setup(SUNMatrix A) {
    int rc = own_ops_->setup(solver_.ls, A);
    if (rc != 0)
        return rc;
    const std::size_t k = weight_gx_.size();
    sunrealtype gamma = 0.0;
    CVodeGetCurrentGamma(solver_.mem, &gamma);
    gamma_ = static_cast<double>(gamma);
    grow(solved_jump_, k);
    small_.assign(k * k, 0.0);
    for (std::size_t j = 0; j < k; ++j) {
        rc = own_ops_->solve(solver_.ls, A, solved_jump_[j], jump_[j], 0.0);
        if (rc != 0)
            return rc;
        const double *w = N_VGetArrayPointer(solved_jump_[j]);
        for (std::size_t i = 0; i < k; ++i) {
            double along = 0.0;
            for (std::size_t s = 0; s < n_; ++s)
                along += weight_gx_[i][s] * w[s];
            small_[i * k + j] = (i == j ? 1.0 : 0.0) - gamma_ * along;
        }
    }
    return 0;
}

int HeldSlides::solve(SUNMatrix A, N_Vector x, N_Vector b, sunrealtype tol) {
    const int rc = own_ops_->solve(solver_.ls, A, x, b, tol);
    const std::size_t k = weight_gx_.size();
    if (rc != 0 || k == 0)
        return rc;
    double *v = N_VGetArrayPointer(x);
    std::vector<double> along(k, 0.0);
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t s = 0; s < n_; ++s)
            along[i] += weight_gx_[i][s] * v[s];
    if (!solve_small(small_, along, k))
        return 1; // a shorter step may do
    for (std::size_t j = 0; j < k; ++j) {
        const double *w = N_VGetArrayPointer(solved_jump_[j]);
        for (std::size_t s = 0; s < n_; ++s)
            v[s] += gamma_ * along[j] * w[s];
    }
    return 0;
}

int HeldSlides::project_fn(sunrealtype t, N_Vector y, N_Vector corr, sunrealtype /*eps*/,
                           N_Vector /*err*/, void *user_data) {
    return guard_cvode_callback(user_data, [&] {
        return static_cast<CvodeUserData *>(user_data)->held_slides->project(t, y, corr);
    });
}

// The step's own error moves a state off a surface that is not flat. It is put back along the jump
// of the flow, the way the switch itself would bring it back: no conserved total moves.
int HeldSlides::project(double t, N_Vector y, N_Vector corr) {
    N_VConst(0.0, corr);
    const double *x = N_VGetArrayPointer(y);
    const bool off = std::any_of(slides_.begin(), slides_.end(), [&](const Slide &slide) {
        const Member &first = slide.front();
        HeldNormal at;
        read_normal(t, x, first.surface, first.boundary, at);
        return std::fabs(at.g) > held::kHeldSlideBand * held_root_tol_g(root(first.surface),
                                                                        solver_.rtol, solver_.atol,
                                                                        solver_.atol_v, x,
                                                                        at.species, at.gx);
    });
    if (!off)
        return 0;
    const int rc = read_flows(t, y, body());
    if (rc != 0)
        return rc;
    if (!weigh(t, x))
        return 1;
    std::vector<double> by(slides_.size());
    for (std::size_t i = 0; i < by.size(); ++i)
        by[i] = normals_[i].g;
    if (!solve_small(A_, by, by.size()))
        return 1;
    for (std::size_t j = 0; j < by.size(); ++j) {
        N_VLinearSum(1.0, corr, by[j], f_[j + 1], corr);
        N_VLinearSum(1.0, corr, -by[j], f_[0], corr);
    }
    return 0;
}

} // namespace bngsim
