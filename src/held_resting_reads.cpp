// The switches that events read with the state at rest on them. See held_resting_reads.hpp.

#include "held_resting_reads.hpp"

#include "bngsim/types.hpp"
#include "held_slides.hpp"
#include "held_surfaces.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <tuple>
#include <utility>

namespace bngsim::held {

namespace {

int sign_of(double v) { return v > 0.0 ? 1 : v < 0.0 ? -1 : 0; }

int bits_in(std::uint64_t c) { return static_cast<int>(std::bitset<64>(c).count()); }

std::string number(double v) {
    std::ostringstream out;
    out << std::setprecision(6) << v;
    return out.str();
}

std::optional<double> as_number(const std::string &text) {
    std::istringstream in(text);
    double v = 0.0;
    return in >> v && in.eof() ? std::optional<double>(v) : std::nullopt;
}

// Whether its triggers turn on nothing else.
bool is_alone(const HeldEventRead &read) { return read.gates.empty() && !read.is_read_again; }

bool waits(const Event &ev) { return ev.delay_expr_idx >= 0 || ev.delay > 0.0; }

// Puts the model back as it was found, so that the run goes on as if nothing had been read. What it
// holds between two instants is not all of one state: the root functions bring only what they read
// themselves up to date, and a side kept of a trigger is judged by what the rest was left at. The
// rates a model reads with rateOf are no part of this, as whatever reads one works it out first.
class AsFound {
  public:
    explicit AsFound(NetworkModel &model)
        : model_(model), t_(model.current_time()), functions_(model.function_value_cache()) {
        species_.reserve(model.species().size());
        totals_.reserve(model.observables().size());
        values_.reserve(model.parameters().size());
        for (const Species &sp : model.species())
            species_.push_back(sp.concentration);
        for (const Observable &o : model.observables())
            totals_.push_back(o.total);
        for (const Parameter &p : model.parameters())
            values_.push_back(p.value);
    }
    ~AsFound() {
        auto &species = const_cast<std::vector<Species> &>(model_.species());
        for (std::size_t i = 0; i < species_.size(); ++i)
            species[i].concentration = species_[i];
        auto &observables = const_cast<std::vector<Observable> &>(model_.observables());
        for (std::size_t i = 0; i < totals_.size(); ++i)
            observables[i].total = totals_[i];
        auto &parameters = const_cast<std::vector<Parameter> &>(model_.parameters());
        for (std::size_t i = 0; i < values_.size(); ++i)
            parameters[i].value = values_[i];
        const_cast<std::vector<double> &>(model_.function_value_cache()).swap(functions_);
        model_.set_current_time(t_);
    }
    AsFound(const AsFound &) = delete;
    AsFound &operator=(const AsFound &) = delete;

  private:
    NetworkModel &model_;
    double t_;
    std::vector<double> functions_;
    std::vector<double> species_;
    std::vector<double> totals_;
    std::vector<double> values_;
};

// Brings what `plan` lists up to date at (t, x), and puts it back as it was found. `written`: the
// parameters that its functions write. Not where the plan is full.
class ReadFor {
  public:
    ReadFor(NetworkModel &model, const NetworkModel::ReadPlan &plan,
            const std::vector<int> &written, double t, const double *x)
        : model_(model), plan_(plan), written_(written), t_(model.current_time()) {
        auto &species = const_cast<std::vector<Species> &>(model.species());
        for (const int i : plan.species)
            kept_.push_back(
                std::exchange(species[static_cast<std::size_t>(i)].concentration, x[i]));
        for (const int i : plan.observables)
            kept_.push_back(model.observables()[static_cast<std::size_t>(i)].total);
        for (const int i : written)
            kept_.push_back(model.parameters()[static_cast<std::size_t>(i)].value);
        for (const int i : plan.functions)
            kept_.push_back(model.function_value_cache()[static_cast<std::size_t>(i)]);
        model.evaluate_read_plan(t, x, plan);
    }
    ~ReadFor() {
        auto kept = kept_.begin();
        for (const int i : plan_.species)
            const_cast<Species &>(model_.species()[static_cast<std::size_t>(i)]).concentration =
                *kept++;
        for (const int i : plan_.observables)
            const_cast<Observable &>(model_.observables()[static_cast<std::size_t>(i)]).total =
                *kept++;
        for (const int i : written_)
            const_cast<Parameter &>(model_.parameters()[static_cast<std::size_t>(i)]).value =
                *kept++;
        for (const int i : plan_.functions)
            const_cast<double &>(model_.function_value_cache()[static_cast<std::size_t>(i)]) =
                *kept++;
        model_.set_current_time(t_);
    }
    ReadFor(const ReadFor &) = delete;
    ReadFor &operator=(const ReadFor &) = delete;

  private:
    NetworkModel &model_;
    const NetworkModel::ReadPlan &plan_;
    const std::vector<int> &written_;
    const double t_;
    std::vector<double> kept_;
};

// The corners of `n` surfaces that are read: below them all, above them all, and each alone on the
// other side from the rest. Of up to three, that is every one there is.
std::vector<std::uint64_t> corners_of(std::size_t n) {
    const std::uint64_t all = (std::uint64_t{1} << n) - 1;
    std::vector<std::uint64_t> out{0, all};
    for (std::size_t k = 0; n > 1 && k < n; ++k)
        for (const std::uint64_t c : {std::uint64_t{1} << k, all ^ (std::uint64_t{1} << k)})
            if (std::find(out.begin(), out.end(), c) == out.end())
                out.push_back(c);
    return out;
}

} // namespace

void RestingReads::attach(const HeldRootRuntime *roots,
                          const std::function<int(const std::string &)> &compile) {
    roots_ = roots;
    fell_.assign(static_cast<std::size_t>(m_.n_events), 0);
    gate_ids_.clear();
    read_by_.resize(fell_.size());
    in_trigger_of_.resize(fell_.size());
    for (const HeldEventRead &read : plan_.event_reads) {
        Surface s;
        s.read = &read;
        s.residual_id = compile(read.residual_expr);
        s.gt_id = read.gt_expr == "0" ? -1 : compile(read.gt_expr);
        for (const HeldPartial &p : read.gx) {
            s.gx_ids.push_back(compile(p.expr));
            s.species.push_back(p.species);
            if (const std::optional<double> v = as_number(p.expr); v && s.gt_id < 0)
                s.factors.push_back(*v);
        }
        for (const std::string &text : read.gates) {
            const int id = compile(text);
            const auto same = std::find(gate_ids_.begin(), gate_ids_.end(), id);
            s.gates.push_back(static_cast<std::size_t>(same - gate_ids_.begin()));
            if (same == gate_ids_.end())
                gate_ids_.push_back(id);
        }
        for (const int ei : read.events)
            read_by_[static_cast<std::size_t>(ei)].push_back(surfaces_.size());
        for (const int ei : read.triggers)
            in_trigger_of_[static_cast<std::size_t>(ei)].push_back(surfaces_.size());
        surfaces_.push_back(std::move(s));
    }
    if (surfaces_.empty())
        return;
    std::vector<int> ids = gate_ids_;
    for (const Surface &s : surfaces_) {
        ids.push_back(s.residual_id);
        if (s.gt_id >= 0)
            ids.push_back(s.gt_id);
        ids.insert(ids.end(), s.gx_ids.begin(), s.gx_ids.end());
    }
    reads_ = m_.model.kept_read_plan(ids);
    written_.clear();
    const std::vector<Parameter> &parameters = m_.model.parameters();
    for (const int f : reads_.functions) // each in the parameter of its name, where there is one
        for (std::size_t p = 0; p < parameters.size(); ++p)
            if (parameters[p].name == m_.model.functions()[static_cast<std::size_t>(f)].name)
                written_.push_back(static_cast<int>(p));
}

// ─── Where the run goes ─────────────────────────────────────────────────────

void RestingReads::begin(double t, const double *x) {
    for (Surface &s : surfaces_)
        s.g_start = normal_at(s, t, x).g;
    leave_at(t, x);
    survey(t, x);
    have_read(t, x);
}

void RestingReads::take_over(const std::vector<std::pair<char, int>> &arrived,
                             const std::vector<int> &fell, double t, const double *x) {
    if (arrived.size() != surfaces_.size() || fell.size() != fell_.size())
        return;
    fell_ = fell;
    for (std::size_t k = 0; k < surfaces_.size(); ++k)
        std::tie(surfaces_[k].arrived, surfaces_[k].past) = arrived[k];
    survey(t, x);
    have_read(t, x);
}

std::vector<std::pair<char, int>> RestingReads::arrived() const {
    std::vector<std::pair<char, int>> out;
    for (const Surface &s : surfaces_)
        out.emplace_back(s.arrived, s.past);
    return out;
}

void RestingReads::look(double t, const double *x, const Ask &ask) {
    if (surfaces_.empty())
        return;
    survey(t, x);
    const std::vector<int> turned = may_have_turned(t, x);
    if (!turned.empty()) {
        const AsFound found(m_.model);
        m_.at(t, x);
        for (const int ei : turned)
            if (const EventNow now = ask(ei); now.turns)
                refuse_a_turn(ei, near_of(ei, /*in_trigger=*/true), now.holds, now.holds, now.waits,
                              /*at_instant=*/false, t, x);
    }
    remember(t, x);
}

// The events whose triggers may be another thing on a side of a surface than they were when last
// read: it was not near then, or something else that the trigger turns on has changed.
std::vector<int> RestingReads::may_have_turned(double t, const double *x) {
    std::vector<int> events;
    std::optional<std::vector<int>> now;
    for (const Surface &s : surfaces_) {
        if (!s.near || (s.was_near && is_alone(*s.read)))
            continue;
        if (!now && !s.gates.empty())
            now = gates_at(t, x);
        if (!s.was_near || s.read->is_read_again ||
            std::any_of(s.gates.begin(), s.gates.end(), [&](std::size_t k) {
                return gates_.size() != now->size() || (*now)[k] != gates_[k];
            }))
            events.insert(events.end(), s.read->triggers.begin(), s.read->triggers.end());
    }
    if (now)
        gates_ = std::move(*now);
    std::sort(events.begin(), events.end());
    events.erase(std::unique(events.begin(), events.end()), events.end());
    return events;
}

void RestingReads::come_to_instant(double t, const double *x, const Ask &ask) {
    if (surfaces_.empty())
        return;
    moved_gates_.reset();
    survey(t, x);
    if (any_near()) {
        const AsFound found(m_.model);
        const double dt = smallest_probe(t, solver_.last_step());
        // The run has the slots of what it crosses here on their far side by now.
        before_ = true;
        look(t - dt, moved_on(t, x, -dt).data(), ask);
        before_ = false;
    } else {
        look(t, x, ask);
    }
    forget_rests();
}

// A threshold may be on the state since the switches of the instant turned.
void RestingReads::will_read(double t, const double *x) {
    if (!surfaces_.empty())
        survey(t, x);
}

// What is read of them later is compared with what they are a little further on, where a strict
// one has turned.
void RestingReads::have_read(double t, const double *x) {
    if (surfaces_.empty())
        return;
    moved_gates_.reset();
    if (!any_near()) {
        remember(t, x);
        return;
    }
    const double dt = smallest_probe(t, solver_.last_step());
    remember(t + dt, moved_on(t, x, dt).data());
    gates_ = gates_at(t_last_, x_last_.data());
    leave_at(t, x);
}

void RestingReads::will_write(double t, const double *x) {
    if (!surfaces_.empty())
        remember(t, x);
}

void RestingReads::remember(double t, const double *x) {
    t_last_ = t;
    x_last_.assign(x, x + m_.ns);
    if (!before_ && roots_ != nullptr && roots_->branches != nullptr)
        slots_last_ = *roots_->branches;
    for (std::size_t k = 0; k < surfaces_.size(); ++k) {
        Surface &s = surfaces_[k];
        s.was_near = s.near;
        // Off the surface, a trigger that has not turned back is on the side it fell to.
        for (const int ei : s.read->triggers)
            if (int &on = fell_[static_cast<std::size_t>(ei)];
                s.off && on == static_cast<int>(k) + 1)
                on = 0;
    }
}

// The slots that the sides are read with: the run's, or what they were when the triggers were last
// read.
std::vector<double> RestingReads::slots() const {
    if (roots_ == nullptr || roots_->branches == nullptr)
        return {};
    return before_ ? slots_last_ : *roots_->branches;
}

// Set onto the surface, the state is where the model has it. Set beside it, or the surface to a
// state that was at rest off it, it is where rounding has it.
void RestingReads::wrote(const std::vector<char> &written, double t, const double *x) {
    if (surfaces_.empty())
        return;
    moved_gates_.reset();
    forget_rests();
    for (Surface &s : surfaces_) {
        if (std::any_of(s.species.begin(), s.species.end(),
                        [&](int sp) { return written[static_cast<std::size_t>(sp)] != 0; })) {
            s.g_start = 0.0;
            s.arrived = normal_at(s, t, x).g != 0.0 ? 1 : 0;
            s.past = 0;
        }
    }
    survey(t, x);
    leave_at(t, x);
}

// ─── Where the state is ─────────────────────────────────────────────────────

// Puts at (t, x) what the residuals, their partials and the gates read of the model. The rest of it
// stays where it is, until at() or leave_at().
void RestingReads::put_reads_at(double t, const double *x) {
    if (reads_.full) {
        m_.at(t, x);
        return;
    }
    for (const int i : reads_.species)
        const_cast<Species &>(m_.model.species()[static_cast<std::size_t>(i)]).concentration = x[i];
    m_.model.evaluate_read_plan(t, x, reads_);
}

HeldNormal RestingReads::normal_at(const Surface &s, double t, const double *x) {
    put_reads_at(t, x);
    return held_read_normal(m_.model, s.residual_id, s.gt_id, s.read->gx, s.gx_ids);
}

// Reads where the state is from each surface.
void RestingReads::survey(double t, const double *x) {
    f_.clear();
    std::optional<AsFound> found;
    std::optional<ReadFor> read;
    for (Surface &s : surfaces_) {
        // Whether it has arrived may turn on a rounding of the residual.
        if (s.rest && s.arrived != 0) {
            measure(s, x);
        } else {
            if (reads_.full && !found) {
                found.emplace(m_.model);
                m_.at(t, x);
            } else if (!reads_.full && !read) {
                read.emplace(m_.model, reads_, written_, t, x);
            }
            const HeldNormal n =
                held_read_normal(m_.model, s.residual_id, s.gt_id, s.read->gx, s.gx_ids);
            s.g = n.g;
            s.band = kHeldRestBand * std::sqrt(static_cast<double>(n.species.size())) *
                     held_state_tol_g(tol_, x, n.species, n.gx);
            if (s.factors.size() == s.species.size()) {
                s.rest = s.g;
                for (std::size_t i = 0; i < s.factors.size(); ++i)
                    *s.rest -= s.factors[i] * x[s.species[i]];
            }
        }
        s.off = std::isfinite(s.band) && std::fabs(s.g) > s.band;
        if (slides_on(s)) {
            s.arrived = 0;
            s.g_start = 0.0;
        } else if (s.off || (s.g_start != 0.0 && s.g != s.g_start)) {
            s.arrived = 1;
        }
        if (s.off)
            s.past = -sign_of(s.g);
        s.near = !s.off && s.arrived != 0 && s.band > 0.0 && std::fabs(s.g) <= s.band;
    }
}

void RestingReads::forget_rests() {
    for (Surface &s : surfaces_)
        if (!s.read->has_fixed_rest)
            s.rest.reset();
}

// How far the state is from the surface, and the band, without the model.
void RestingReads::measure(Surface &s, const double *x) {
    s.g = *s.rest;
    for (std::size_t i = 0; i < s.factors.size(); ++i)
        s.g += s.factors[i] * x[s.species[i]];
    s.band = kHeldRestBand * std::sqrt(static_cast<double>(s.species.size())) *
             held_state_tol_g(tol_, x, s.species, s.factors);
}

// Whether something else that its triggers turn on is not, at the instant (t, x) and a little past
// it, as it was when they were last read.
bool RestingReads::a_gate_moved(const Surface &s, double t, const double *x) {
    if (!moved_gates_) {
        const double dt = smallest_probe(t, solver_.last_step());
        const std::vector<int> here = gates_at(t, x);
        const std::vector<int> after = gates_at(t + dt, moved_on(t, x, dt).data());
        leave_at(t, x);
        moved_gates_.emplace(here.size(), 1);
        for (std::size_t k = 0; k < here.size() && gates_.size() == here.size(); ++k)
            (*moved_gates_)[k] = here[k] != gates_[k] || after[k] != gates_[k] ? 1 : 0;
    }
    return std::any_of(s.gates.begin(), s.gates.end(),
                       [&](std::size_t k) { return (*moved_gates_)[k] != 0; });
}

// The signs at (t, x) of what else the triggers turn on.
std::vector<int> RestingReads::gates_at(double t, const double *x) {
    if (gate_ids_.empty())
        return {};
    std::optional<AsFound> found;
    std::optional<ReadFor> read;
    if (reads_.full) {
        found.emplace(m_.model);
        m_.at(t, x);
    } else {
        read.emplace(m_.model, reads_, written_, t, x);
    }
    std::vector<int> out;
    for (const int gate : gate_ids_)
        out.push_back(sign_of(m_.eval.evaluate(gate)));
    return out;
}

bool RestingReads::any_near() const {
    return std::any_of(surfaces_.begin(), surfaces_.end(), [](const Surface &s) { return s.near; });
}

// Whether a slide has the state on the surface, along this one or along another that reads the same
// species: the model has it there.
bool RestingReads::slides_on(const Surface &s) const {
    if (roots_ == nullptr || !roots_->sliding())
        return false;
    for (std::size_t r = 0; r < plan_.roots.size(); ++r) {
        const auto &gx = plan_.roots[r].gx;
        if (roots_->slid_along(static_cast<int>(r)) &&
            std::all_of(s.species.begin(), s.species.end(), [&](int sp) {
                return std::any_of(gx.begin(), gx.end(),
                                   [&](const HeldPartial &p) { return p.species == sp; });
            }))
            return true;
    }
    return false;
}

void RestingReads::flows(double t, const double *x, std::vector<double> &f) {
    f.resize(static_cast<std::size_t>(m_.ns));
    if (roots_ != nullptr && roots_->sliding())
        roots_->slides->flows(t, x, f.data());
    else
        derivs_as_stepped(m_.data, t, x, f.data());
}

std::vector<double> RestingReads::moved_on(double t, const double *x, double dt) {
    if (f_.empty())
        flows(t, x, f_);
    std::vector<double> there(x, x + m_.ns);
    for (std::size_t i = 0; i < there.size(); ++i)
        if (std::isfinite(f_[i]))
            there[i] += dt * f_[i];
    return there;
}

// Whether the state, near the surface, is at rest there: its flow does not take it past it. One
// that dies away covers less than its speed times the time left, so it is read again a band further
// on, where it has to go the same way still. One that goes back to the side it came from has not
// been past the surface but by rounding.
bool RestingReads::at_rest(const Surface &s, double t, const double *x) {
    if (f_.empty())
        flows(t, x, f_);
    const HeldNormal n = normal_at(s, t, x);
    const double speed = n.gt + n.along(f_.data());
    if (n.gt == 0.0 && std::all_of(s.species.begin(), s.species.end(),
                                   [&](int sp) { return f_[static_cast<std::size_t>(sp)] == 0.0; }))
        return dies_away_there(s, t, x);
    if (speed == 0.0)
        return true;
    if (s.past * speed < 0.0)
        return !is_carried_over(s, n, t, x);
    const double dt = s.band / std::fabs(speed);
    const std::vector<double> there = moved_on(t, x, dt);
    const double then = std::min(t + dt, t_end_);
    std::vector<double> f;
    flows(then, there.data(), f);
    const HeldNormal on = normal_at(s, then, there.data());
    return !((on.gt + on.along(f.data())) * speed > 0.0) && // NaN is at rest
           !is_carried_over(s, n, t, x);
}

// Whether what drives the state takes it over the surface. In `A' = 1e10*(B - A)` A is where B has
// it, and its own flow there is mostly the solver's error. So the rest is moved on by about a step,
// with A already a band across, and A has to go further that way still. That is asked twice: a
// driver that is at rest itself goes back.
bool RestingReads::is_carried_over(const Surface &s, const HeldNormal &n, double t,
                                   const double *x) {
    const double dt = std::min(solver_.last_step(), t_end_ - t);
    double norm2 = 0.0;
    for (const double gx : n.gx)
        norm2 += gx * gx;
    if (!(dt > 0.0) || !(norm2 > 0.0))
        return false;
    const auto goes_on = [&](double way) {
        std::vector<double> there(x, x + m_.ns);
        std::vector<double> f = f_;
        for (const double then : {t + dt, std::min(t + 2.0 * dt, t_end_)}) {
            for (std::size_t i = 0; i < there.size(); ++i)
                there[i] += dt * f[i];
            for (std::size_t k = 0; k < n.gx.size(); ++k)
                there[static_cast<std::size_t>(n.species[k])] =
                    x[n.species[k]] + way * s.band * n.gx[k] / norm2;
            flows(then, there.data(), f);
            if (!(way * n.along(f.data()) > 0.0)) // NaN does not
                return false;
        }
        return true;
    };
    return (s.past >= 0 && goes_on(1.0)) || (s.past <= 0 && goes_on(-1.0));
}

// Of a state that stands still: whether a flow that dies away towards the surface has left it
// there. `A' = if(A < cap, 1, 0)` does not die away, and takes A onto the cap.
bool RestingReads::dies_away_there(const Surface &s, double t, const double *x) {
    Surface one = s;
    Sides sides;
    bool dies = false;
    if (sides_of({&one}, t, x, sides)) {
        const HeldNormal n = normal_at(s, t, x);
        std::vector<double> across(static_cast<std::size_t>(m_.ns));
        for (std::size_t i = 0; i < across.size(); ++i)
            across[i] = sides.x[1][i] - sides.x[0][i];
        const double wide = n.along(across.data());
        for (const std::size_t side : {0, 1}) {
            if (!sides.branches.empty())
                m_.model.set_branch_values(sides.branches[side]);
            const auto speed = [&](double off) {
                std::vector<double> at = sides.x[side];
                for (std::size_t i = 0; i < at.size(); ++i)
                    at[i] += (side == 0 ? -off : off) / wide * across[i];
                std::vector<double> f;
                flows(t, at.data(), f);
                return n.along(f.data());
            };
            dies = dies || std::fabs(speed(0.0)) < 0.5 * std::fabs(speed(s.band));
        }
    }
    leave_at(t, x);
    return dies;
}

RestingReads::On RestingReads::near_of(int ei, bool in_trigger) {
    On out;
    for (const std::size_t k :
         (in_trigger ? in_trigger_of_ : read_by_)[static_cast<std::size_t>(ei)])
        if (Surface &s = surfaces_[k];
            s.near && !slides_on(s) && out.size() < 63) // the bits of a corner, and one to spare
            out.push_back(&s);
    return out;
}

RestingReads::On RestingReads::at_rest_of(const On &near, double t, const double *x) {
    On out;
    for (Surface *s : near)
        if (at_rest(*s, t, x))
            out.push_back(s);
        else
            s->past = 0; // and if it is turned round here, it goes back past it
    leave_at(t, x);
    return out;
}

// ─── The sides ──────────────────────────────────────────────────────────────

// Moves `x` onto the surface, and then to the side `way` of it by a few roundings.
bool RestingReads::put_beside(const Surface &s, int way, double t, std::vector<double> &x) {
    const HeldNormal n = normal_at(s, t, x.data());
    double terms = 0.0;
    double norm2 = 0.0;
    for (std::size_t k = 0; k < n.gx.size(); ++k) {
        terms += std::fabs(n.gx[k] * x[static_cast<std::size_t>(n.species[k])]);
        norm2 += n.gx[k] * n.gx[k];
    }
    if (!(norm2 > 0.0) || !std::isfinite(norm2))
        return false;
    const auto moved = [&](const std::vector<double> &from, double by) {
        std::vector<double> to = from;
        for (std::size_t k = 0; k < n.gx.size(); ++k)
            to[static_cast<std::size_t>(n.species[k])] += by * n.gx[k] / norm2;
        return to;
    };
    const auto residual = [&](const std::vector<double> &at) {
        put_reads_at(t, at.data());
        return m_.eval.evaluate(s.residual_id);
    };
    std::vector<double> on = x;
    double g = n.g;
    for (int again = 0; again < 4 && g != 0.0; ++again) {
        std::vector<double> nearer = moved(on, -g);
        const double left = residual(nearer);
        if (!(std::fabs(left) < std::fabs(g))) // NaN is not
            break;
        on = std::move(nearer);
        g = left;
    }
    for (double by = std::max(kHeldOnToRounding * terms, 1e-9 * s.band); by <= s.band; by *= 2.0) {
        if (sign_of(residual(moved(on, way * by))) != way)
            continue;
        x = moved(on, way * 4.0 * by);
        return sign_of(residual(x)) == way;
    }
    return false;
}

// Puts `x` at each corner of the surfaces `on`, and the slots as they are there. False where the
// state cannot be put beside one that is alone. One of several stays where the run has it.
bool RestingReads::sides_of(const On &on, double t, const double *x, Sides &out) {
    out.corners = corners_of(on.size());
    out.x.assign(out.corners.size(), std::vector<double>(x, x + m_.ns));
    for (std::size_t c = 0; c < out.corners.size(); ++c)
        for (std::size_t k = 0; k < on.size(); ++k)
            if (!put_beside(*on[k], (out.corners[c] >> k & 1) != 0 ? 1 : -1, t, out.x[c]) &&
                on.size() == 1)
                return false;
    set_slots(on, t, out);
    return true;
}

// The slots at each corner: as slots() has them, with those of a surface that corners are on either
// side of as their conditions have them there.
void RestingReads::set_slots(const On &on, double t, Sides &sides) {
    if (roots_ == nullptr || roots_->branches == nullptr)
        return;
    const std::size_t n = sides.x.size();
    std::vector<std::vector<double>> u(n);
    sides.branches.assign(n, slots());
    m_.model.set_branch_values(sides.branches.front());
    for (std::size_t c = 0; c < n; ++c)
        held_eval_roots(m_.model, roots_, t, sides.x[c].data(), u[c]);
    for (std::size_t r = 0; r < plan_.roots.size(); ++r) {
        const HeldRoot &root = plan_.roots[r];
        if (root.surface_kind != HeldSurfaceKind::Zero || roots_->slid_along(static_cast<int>(r)))
            continue;
        const double lift = roots_->roots[r].lift;
        bool below = false;
        bool above = false;
        for (const std::vector<double> &at : u) {
            below = below || at[r] + lift < 0.0;
            above = above || at[r] + lift > 0.0;
        }
        const bool is_one = std::any_of(on.begin(), on.end(), [&](const Surface *s) {
            return s->read->root == static_cast<int>(r);
        });
        if (!(below && above) && !is_one)
            continue;
        for (const HeldRootSlot &sl : root.slots)
            for (std::size_t c = 0; c < n; ++c)
                sides.branches[c][static_cast<std::size_t>(sl.slot)] =
                    slot_value_at(sl, u[c][r] + lift, 1.0);
    }
    for (std::size_t c = 0; c < n; ++c) {
        bool in_rhs = false;
        m_.model.set_branch_values(sides.branches[c]);
        held_update_dependents(m_.model, roots_, sides.branches[c], t, sides.x[c].data(), in_rhs);
    }
    m_.model.set_branch_values(*roots_->branches);
}

void RestingReads::at_each_corner(const On &on, double t, const double *x,
                                  const std::function<void(std::size_t)> &read) {
    Sides sides;
    if (!sides_of(on, t, x, sides))
        return;
    const std::mt19937_64 draws = draws_;
    for (std::size_t c = 0; c < sides.x.size(); ++c) {
        if (!sides.branches.empty())
            m_.model.set_branch_values(sides.branches[c]);
        m_.at(t, sides.x[c].data());
        draws_ = draws; // the same at each, and none of them taken
        read(c);
    }
    draws_ = draws;
}

void RestingReads::leave_at(double t, const double *x) {
    if (roots_ != nullptr && roots_->branches != nullptr)
        m_.model.set_branch_values(*roots_->branches);
    m_.at(t, x);
}

// ─── What an event reads ────────────────────────────────────────────────────

void RestingReads::refuse_a_turn(int ei, bool was, bool now, bool waits, double t,
                                 const double *x) {
    On on = near_of(ei, /*in_trigger=*/true);
    if (was == now && std::all_of(on.begin(), on.end(), [&](const Surface *s) {
            return s->was_near && !s->read->is_read_again &&
                   (s->gates.empty() || !a_gate_moved(*s, t, x));
        }))
        return;
    refuse_a_turn(ei, std::move(on), was, now, waits, /*at_instant=*/true, t, x);
}

void RestingReads::refuse_a_turn(int ei, On on, bool was, bool now, bool waits, bool at_instant,
                                 double t, const double *x) {
    int &fell = fell_[static_cast<std::size_t>(ei)];
    // Of the surfaces that it only passes, both sides are its own. One of several would hide that
    // the trigger turns as it is passed: each side is compared with itself.
    const bool several = on.size() > 1;
    if (several)
        on = at_rest_of(on, t, x);
    int apart = on.empty() ? 0 : turns_apart(ei, on, was, now, at_instant, t, x);
    if (apart != 0 && !several) {
        leave_at(t, x);
        on = at_rest_of(on, t, x);
        apart = on.empty() ? 0 : turns_apart(ei, on, was, now, at_instant, t, x);
    }
    leave_at(t, x);
    if ((apart > 0 || (apart < 0 && waits)) && does_something(ei, on, t, x))
        refuse(on, *on.front(), ei, t,
               std::string("whether its trigger turns ") + (apart > 0 ? "true" : "false") +
                   " here depends on the side of that surface the state is on. That side");
    if (now && !was && fell != 0) {
        const Surface &s = surfaces_[static_cast<std::size_t>(fell) - 1];
        if (does_something(ei, {}, t, x))
            refuse({}, s, ei, t,
                   "whether its trigger turns true here depends on whether it had turned false as "
                   "the state was at rest there. That");
    }
    // That it falls does nothing here, but it can turn true again as the state leaves.
    if (now != was)
        fell = !now && apart != 0 ? static_cast<int>(on.front() - surfaces_.data()) + 1 : 0;
}

int RestingReads::turns_apart(int ei, const On &on, bool was, bool now, bool at_instant, double t,
                              const double *x) {
    // With the species that the surfaces read where they are now.
    const auto pinned = [&](std::vector<double> there) {
        for (const Surface *s : on)
            for (const int sp : s->species)
                there[static_cast<std::size_t>(sp)] = x[sp];
        return there;
    };
    const std::vector<char> here = trigger_at(ei, on, t, x);
    // A surface that an event has just set to where the state is had it on one side before.
    std::vector<char> before(here.size(), was ? 1 : 0);
    if (!at_instant ||
        std::all_of(on.begin(), on.end(), [](const Surface *s) { return s->was_near; })) {
        const bool was_before = std::exchange(before_, true);
        before = trigger_at(ei, on, t_last_, pinned(x_last_).data());
        before_ = was_before;
    }
    // A strict one turns a little past its instant.
    std::vector<char> after = here;
    if (at_instant) {
        const double dt = smallest_probe(t, solver_.last_step());
        leave_at(t, x);
        after = trigger_at(ei, on, t + dt, pinned(moved_on(t, x, dt)).data());
    }
    int out = 0;
    for (std::size_t c = 0; c < here.size(); ++c) {
        const bool then = here[c] != 0 || after[c] != 0;
        if ((before[c] == 0 && then) != (now && !was))
            return 1;
        if ((before[c] != 0 && !then) != (was && !now))
            out = -1;
    }
    return out;
}

std::vector<char> RestingReads::trigger_at(int ei, const On &on, double t, const double *x) {
    std::vector<char> out(corners_of(on.size()).size(), 0);
    at_each_corner(on, t, x, [&](std::size_t c) { out[c] = m_.trigger_as_written(ei) ? 1 : 0; });
    return out;
}

// Whether event `ei`, fired here, changes anything: `at (V < 0): V = 0` may fire or not.
bool RestingReads::does_something(int ei, const On &on, double t, const double *x) {
    const Event &ev = m_.event(ei);
    if (waits(ev))
        return true;
    const On read = at_rest_of(near_of(ei, /*in_trigger=*/false), t, x);
    bool any = false;
    const auto read_here = [&](std::size_t) {
        any = any || std::any_of(ev.assignments.begin(), ev.assignments.end(), [&](const auto &a) {
                  const auto sp = static_cast<std::size_t>(a.first);
                  const double v = m_.eval.evaluate(a.second);
                  return !(std::fabs(v - x[sp]) <= kHeldRestBand * tol_.at(sp, x[sp])); // NaN does
              });
    };
    if (read.empty())
        read_here(0);
    else
        at_each_corner(read, t, x, read_here);
    leave_at(t, x);
    return any && !(on.size() == 1 && read.size() == 1 && only_sets_flags(ei, *on.front(), t, x));
}

// Whether all that event `ei` does, fired at rest on `s`, is to set flags that say which side the
// state is on, and that no rate heeds there: `k*up*(X - q)`, with `up` set where X crosses q.
bool RestingReads::only_sets_flags(int ei, Surface &s, double t, const double *x) {
    // A switch may turn on what a flag does.
    if (!plan_.branches.empty() || s.gt_id >= 0 || s.species.size() != 1)
        return false;
    const auto asked = flags_.find(ei);
    const Flags &flags = asked != flags_.end()
                             ? asked->second
                             : flags_.emplace(ei, find_flags(m_.model, ei)).first->second;
    Sides sides;
    if (flags.species != s.species.front() || !sides_of({&s}, t, x, sides))
        return false;
    // The rates are compared on one side of the surface, with the flags of each: on the two sides
    // they differ by the solver's error in the state.
    std::array<std::vector<double>, 2> set{sides.x[0], sides.x[0]};
    const auto &assigned = m_.event(ei).assignments;
    bool holds = true;
    for (std::size_t k = 0; k < assigned.size(); ++k) {
        const int flag = assigned[k].first;
        const auto uf = static_cast<std::size_t>(flag);
        std::array<std::optional<double>, 2> on_side;
        // Each that writes it holds on one side alone, and sets one value there to the end.
        for (const int writer : flags.writers[k]) {
            const Event &ev = m_.event(writer);
            int sides_held = 0;
            for (const double when : {t, t_end_})
                at_each_corner({&s}, when, x, [&](std::size_t side) {
                    if (!m_.trigger_as_written(writer))
                        return;
                    sides_held += side == 0 ? 1 : 3;
                    for (const auto &[species, value] : ev.assignments) {
                        const double v = species == flag ? m_.eval.evaluate(value) : 0.0;
                        if (species != flag)
                            continue;
                        holds = holds && !std::isnan(v) && on_side[side].value_or(v) == v;
                        on_side[side] = v;
                    }
                });
            holds = holds && !waits(ev) && (sides_held == 2 || sides_held == 6);
        }
        if (!holds || !on_side[0] || !on_side[1] ||
            (x[flag] != *on_side[0] && x[flag] != *on_side[1]))
            return false;
        set[0][uf] = *on_side[0];
        set[1][uf] = *on_side[1];
    }
    std::array<std::vector<double>, 2> f;
    leave_at(t, x);
    for (const std::size_t side : {0, 1})
        flows(t, set[side].data(), f[side]);
    leave_at(t, x);
    for (std::size_t i = 0; i < f[0].size(); ++i)
        if (!(std::fabs(f[0][i] - f[1][i]) * (t_end_ - t) <= kHeldRestBand * tol_.at(i, x[i])))
            return false; // NaN is not
    return true;
}

namespace {

// Two corners that are not `alike`, as near each other as there are, and a surface between them.
// Or none.
struct Pair {
    std::size_t surface;
    std::size_t below;
    std::size_t above;
};
std::optional<Pair> two_apart(std::size_t n_surfaces,
                              const std::function<bool(std::size_t, std::size_t)> &alike) {
    const std::vector<std::uint64_t> corners = corners_of(n_surfaces);
    std::optional<Pair> best;
    int least = std::numeric_limits<int>::max();
    for (std::size_t a = 0; a < corners.size(); ++a)
        for (std::size_t b = a + 1; b < corners.size(); ++b) {
            const std::uint64_t between = corners[a] ^ corners[b];
            if (bits_in(between) >= least || alike(a, b))
                continue;
            least = bits_in(between);
            std::size_t k = 0;
            while ((between >> k & 1) == 0)
                ++k;
            const bool a_below = (corners[a] >> k & 1) == 0;
            best = Pair{k, a_below ? a : b, a_below ? b : a};
        }
    return best;
}

} // namespace

void RestingReads::refuse_values(int ei, const std::vector<std::size_t> &which, double t,
                                 const double *x) {
    const On on = at_rest_of(near_of(ei, /*in_trigger=*/false), t, x);
    if (on.empty())
        return;
    const auto &assigned = m_.event(ei).assignments;
    std::vector<std::vector<double>> v(corners_of(on.size()).size());
    at_each_corner(on, t, x, [&](std::size_t c) {
        for (const std::size_t k : which)
            v[c].push_back(m_.eval.evaluate(assigned[k].second));
    });
    leave_at(t, x);
    for (std::size_t k = 0; k < which.size() && !v.front().empty(); ++k) {
        const auto sp = static_cast<std::size_t>(assigned[which[k]].first);
        const std::optional<Pair> apart = two_apart(on.size(), [&](std::size_t a, std::size_t b) {
            const double size = std::max(std::fabs(v[a][k]), std::fabs(v[b][k]));
            return v[a][k] == v[b][k] || std::fabs(v[a][k] - v[b][k]) <= tol_.at(sp, size) ||
                   (std::isnan(v[a][k]) && std::isnan(v[b][k]));
        });
        if (apart)
            refuse(on, *on[apart->surface], ei, t,
                   "it sets " + m_.model.species_names()[sp] + " to " + number(v[apart->below][k]) +
                       " where that residual is below 0 and to " + number(v[apart->above][k]) +
                       " where it is above. Which of the two");
    }
}

void RestingReads::refuse_delay(int ei, double t, const double *x) {
    const Event &ev = m_.event(ei);
    if (ev.delay_expr_idx < 0)
        return;
    const On on = at_rest_of(near_of(ei, /*in_trigger=*/false), t, x);
    if (on.empty())
        return;
    std::vector<double> d(corners_of(on.size()).size(), 0.0);
    at_each_corner(on, t, x, [&](std::size_t c) { d[c] = m_.eval.evaluate(ev.delay_expr_idx); });
    leave_at(t, x);
    const std::optional<Pair> apart = two_apart(on.size(), [&](std::size_t a, std::size_t b) {
        return !(std::fabs(d[a] - d[b]) > tol_.rtol * std::max(std::fabs(d[a]), std::fabs(d[b])));
    });
    if (apart)
        refuse(on, *on[apart->surface], ei, t,
               "its delay is " + number(d[apart->below]) + " where that residual is below 0 and " +
                   number(d[apart->above]) + " where it is above. Which of the two");
}

void RestingReads::refuse_lapse(int ei, double t, const double *x) {
    const On on = at_rest_of(near_of(ei, /*in_trigger=*/true), t, x);
    if (on.empty())
        return;
    const std::vector<char> holds = trigger_at(ei, on, t, x);
    leave_at(t, x);
    if (const std::optional<Pair> apart = two_apart(
            on.size(), [&](std::size_t a, std::size_t b) { return holds[a] == holds[b]; }))
        refuse(on, *on[apart->surface], ei, t,
               "whether its trigger still holds as its delay ends depends on the side of that "
               "surface the state is on. That side");
}

void RestingReads::refuse_order(const std::function<std::vector<std::size_t>()> &first, int ei,
                                double t, const double *x) {
    const On on = at_rest_of(near_of(ei, /*in_trigger=*/false), t, x);
    if (on.empty())
        return;
    std::vector<std::vector<std::size_t>> queued(corners_of(on.size()).size());
    at_each_corner(on, t, x, [&](std::size_t c) { queued[c] = first(); });
    leave_at(t, x);
    if (const std::optional<Pair> apart = two_apart(
            on.size(), [&](std::size_t a, std::size_t b) { return queued[a] == queued[b]; }))
        refuse(on, *on[apart->surface], ei, t,
               "its priority, and so which event goes first here, depends on the side of that "
               "surface the state is on. That side");
}

void RestingReads::refuse(const On &on, const Surface &s, int ei, double t,
                          const std::string &what) const {
    std::ostringstream msg;
    msg << std::setprecision(17) << "At t=" << t
        << " the state has come to rest on the surface of a state-dependent switch that event '"
        << m_.name(ei) << "' reads (residual '" << s.read->residual_expr << "' = " << s.g
        << ", within the " << s.band << " the run's tolerances leave it";
    for (const Surface *other : on)
        if (other != &s)
            msg << "; it is at rest on that of '" << other->read->residual_expr << "' too";
    msg << "): " << what
        << " is set by rounding, not by the model, so bngsim refuses rather than return either.";
    throw StateAtRest(msg.str());
}

} // namespace bngsim::held
