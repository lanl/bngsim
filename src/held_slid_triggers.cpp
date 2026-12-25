// The events' triggers while a run slides. See held_slid_triggers.hpp.

#include "held_slid_triggers.hpp"

#include "held_engine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace bngsim {

namespace {

// Of two residuals that change in the same direction, how many times those of `a` the partials of
// `b` in the state are: by a species both read, as `T - Ts` and `T - 20` read T.
double ratio_of(const HeldNormal &a, const HeldNormal &b) {
    double largest = 0.0;
    double ratio = 0.0;
    for (std::size_t k = 0; k < a.gx.size(); ++k) {
        const auto same = std::find(b.species.begin(), b.species.end(), a.species[k]);
        if (same == b.species.end() || !(std::fabs(a.gx[k]) > largest))
            continue;
        largest = std::fabs(a.gx[k]);
        ratio = b.gx[static_cast<std::size_t>(same - b.species.begin())] / a.gx[k];
    }
    return ratio;
}

} // namespace

SlidTriggers::SlidTriggers(NetworkModel &model, const HeldSolver &solver,
                           const HeldRootRuntime &roots)
    : model_(model), solver_(solver), roots_(roots),
      x_(static_cast<std::size_t>(model.n_species()), 0.0) {}

// ─── Where the state is ─────────────────────────────────────────────────────

void SlidTriggers::at(double t, const double *x) {
    sync_model(model_, t, x, model_.n_species());
    model_.evaluate_deferred_functions();
}

HeldNormal SlidTriggers::read_surface(int surface, double boundary) const {
    const auto s = static_cast<std::size_t>(surface);
    const HeldRootRuntime::RootEntry &r = roots_.roots[s];
    HeldNormal out =
        held_read_normal(model_, r.residual_id, r.gt_id, roots_.plan->roots[s].gx, r.gx_ids);
    out.g -= boundary;
    return out;
}

SlidTriggers::Place SlidTriggers::place(const Match &m) const {
    Place out;
    out.own = comparisons().read(m.root, m.comparison);
    out.of = read_surface(m.surface, m.boundary);
    out.ratio = ratio_of(out.of, out.own);
    for (const int i : out.own.species)
        x_[static_cast<std::size_t>(i)] =
            model_.species()[static_cast<std::size_t>(i)].concentration;
    out.tolerance = held_state_tol_g(solver_.rtol, solver_.atol, solver_.atol_v, x_.data(),
                                     out.own.species, out.own.gx);
    out.size = out.own.size(model_.current_time(), x_.data(), 0.0) + std::fabs(out.own.g);
    out.rounding = held::kHeldRootTolUlps * std::numeric_limits<double>::epsilon() * out.size;
    return out;
}

// The state is put on the surface slid along by a straight line, which a curved one leaves by the
// square of how far that is. Where an event has moved the one off the other, by more than a slide
// lets the state be, it is read where it stands: on its own to within what a slide lets it be, as
// a run that goes on from another starts from a row, which no step has put on the surface.
int SlidTriggers::Place::side() const {
    const double off = ratio * of.g;
    const double rest = held::kHeldRestBand * tolerance + rounding;
    if (std::fabs(off) > rest)
        return std::fabs(own.g) <= rest ? 0 : (own.g > 0.0 ? 1 : -1);
    const double g = own.g - off;
    double band = held::kHeldSlideBand * tolerance + rounding;
    if (off != 0.0)
        band += held::kHeldRestBand * std::fabs(off) * (std::fabs(off) / std::max(size, tolerance));
    return std::fabs(g) <= band ? 0 : (g > 0.0 ? 1 : -1);
}

// ─── The slides ─────────────────────────────────────────────────────────────

void SlidTriggers::begin(double t, const double *x, int surface, double boundary,
                         const std::vector<char> &moves) {
    at(t, x);
    const HeldNormal of = read_surface(surface, boundary);
    for (std::size_t k = 0; k < roots_.event_roots.size(); ++k) {
        for (std::size_t c = 0; c < comparisons().count(k); ++c) {
            double ratio = 0.0;
            if (!held_same_direction(of, comparisons().read(k, c), moves, ratio))
                continue;
            forget([&](const Match &m) { return m.root == k && m.comparison == c; });
            matches_.push_back({k, c, surface, boundary});
        }
    }
}

void SlidTriggers::end(double t, const double *x, int surface, int side, const Flows &flows) {
    bool any = false;
    for (Match &m : matches_) {
        if (m.surface != surface || m.side != 0)
            continue;
        if (!any)
            at(t, x);
        any = true;
        leave(m, side, flows);
    }
    if (any)
        forget([](const Match &m) { return m.surface < 0 && m.side == 0; });
}

// The run leaves the surface `m` was read off, to `side` of it. Where the state is on the
// comparison's own, that is to have the side it goes to; elsewhere it is read as written again.
void SlidTriggers::leave(Match &m, int side, const Flows &flows) {
    const Place here = place(m);
    if (here.side() == 0) {
        m.band = held::kHeldRestBand * here.tolerance + here.rounding;
        const std::vector<double> f = flows();
        std::vector<char> moves(f.size());
        std::transform(f.begin(), f.end(), moves.begin(), [](double v) { return v != 0.0; });
        double ratio = 0.0;
        if (side != 0 && held_same_direction(here.of, here.own, moves, ratio) &&
            held_same_in_time(here.of, here.own, ratio)) {
            m.side = ratio > 0.0 ? side : -side;
            return;
        }
        // The two part here (`T > 20`, as T falls behind a set point that goes on past 20): it is
        // the side the state's own flow takes it to.
        const double speed = here.own.along(f.data()) + here.own.gt;
        m.side = speed > 0.0 ? 1 : (speed < 0.0 ? -1 : 0);
    }
    m.surface = -1;
}

void SlidTriggers::come_to(double t, const double *x, int surface, int side) {
    at(t, x);
    forget([&](const Match &m) {
        return m.surface == surface && m.side != 0 &&
               m.side != (place(m).ratio > 0.0 ? side : -side);
    });
}

void SlidTriggers::go_on_to(double t, const double *x) {
    if (std::none_of(matches_.begin(), matches_.end(), [](const Match &m) { return m.side != 0; }))
        return;
    at(t, x);
    forget([&](const Match &m) { return m.side != 0 && !(std::fabs(residual(m)) <= m.band); });
}

template <class Which> void SlidTriggers::forget(Which which) {
    matches_.erase(std::remove_if(matches_.begin(), matches_.end(), which), matches_.end());
}

double SlidTriggers::least_on_side(double t, const double *x, int surface) {
    double least = std::numeric_limits<double>::infinity();
    const auto is_one = [&](const Match &m) { return m.surface == surface && m.side != 0; };
    if (std::none_of(matches_.begin(), matches_.end(), is_one))
        return least;
    at(t, x);
    for (const Match &m : matches_)
        if (is_one(m))
            least = std::min(least, m.side * residual(m));
    return least;
}

// ─── The triggers ───────────────────────────────────────────────────────────

HeldComparisons::Given SlidTriggers::given(int ei) const {
    HeldComparisons::Given out;
    const int k = matches_.empty() ? -1 : comparisons().root_of(ei);
    for (const Match &m : matches_) {
        if (k < 0 || m.root != static_cast<std::size_t>(k))
            continue;
        if (m.side != 0 && !(std::fabs(residual(m)) <= m.band))
            continue; // well off the surface it left
        const int side = m.side != 0 ? m.side : place(m).side();
        out.add(m.comparison, comparisons().holds(m.root, m.comparison, side));
    }
    return out;
}

// ─── From run to run ────────────────────────────────────────────────────────

std::vector<NetworkModel::CarriedSide> SlidTriggers::sides() const {
    std::vector<NetworkModel::CarriedSide> out;
    for (const Match &m : matches_)
        out.push_back({comparisons().event_of(m.root), static_cast<int>(m.comparison),
                       roots_.text_of(m.surface), m.side, m.band, residual(m)});
    return out;
}

void SlidTriggers::take(const NetworkModel::EventCarry &carry) {
    for (const NetworkModel::CarriedSide &one : carry.sides) {
        const int k = comparisons().root_of(one.event_idx);
        const auto comparison = static_cast<std::size_t>(one.comparison);
        if (k < 0 || comparison >= comparisons().count(static_cast<std::size_t>(k)))
            continue;
        const int surface = roots_.surface_of(one.surface);
        const auto slide = std::find_if(
            carry.slides.begin(), carry.slides.end(),
            [&](const NetworkModel::CarriedSlide &of) { return of.surface == one.surface; });
        if (surface < 0 || (one.side == 0 && slide == carry.slides.end()))
            continue;
        const Match m{static_cast<std::size_t>(k),           comparison, surface,
                      one.side == 0 ? slide->boundary : 0.0, one.side,   one.band};
        forget([&](const Match &of) { return of.root == m.root && of.comparison == m.comparison; });
        matches_.push_back(m);
    }
}

} // namespace bngsim
