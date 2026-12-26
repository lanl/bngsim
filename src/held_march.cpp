// The held engine under the steady-state solver. See held_march.hpp.

#include "held_march.hpp"

#include "bngsim/refusals.hpp"
#include "bngsim/simulator.hpp"
#include "bngsim/steady_state.hpp"
#include "held_settle.hpp"
#include "held_surfaces.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace bngsim {

namespace {

// How far off a surface, over what it is the difference of, a state is on it to rounding.
constexpr double kOnToRounding = 16.0 * std::numeric_limits<double>::epsilon();

// Has the model's species hold `x` for as long as it lives. A run reads its start from them, and
// the solver keeps its own state there.
class SpeciesAt {
  public:
    SpeciesAt(NetworkModel &model, const std::vector<double> &x)
        : model_(model), before_(static_cast<std::size_t>(model.n_species())) {
        model_.get_state_into(before_.data());
        model_.set_state_from(x.data());
    }
    ~SpeciesAt() { model_.set_state_from(before_.data()); }
    SpeciesAt(const SpeciesAt &) = delete;
    SpeciesAt &operator=(const SpeciesAt &) = delete;

  private:
    NetworkModel &model_;
    std::vector<double> before_;
};

// `run()`, or false where the integrator gave up, which a solve may start over from. Any other
// failure of the solver is a refusal of the run by name.
template <class Run> bool unless_it_gives_up(Run run) {
    try {
        run();
        return true;
    } catch (const SolverFailure &e) {
        if (e.flag_name().rfind("CV_", 0) != 0 && e.flag_name() != "stalled")
            throw RunRefused{std::current_exception()};
    } catch (const StateAtRest &) {
        throw RunRefused{std::current_exception()};
    } catch (const TimeSpanOutOfReach &) {
    }
    return false;
}

bool same_values(const std::vector<double> &a, const std::vector<double> &b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), held::same_value);
}

} // namespace

// ─── One march ──────────────────────────────────────────────────────────────

// What a march counts is on its simulator while it is stepped, and is put back after.
void CvodeSimulator::Impl::HeldMarch::Counts::exchange(Impl &impl) {
    std::swap(closed, impl.closed_segments);
    std::swap(reinits, impl.reinits);
    std::swap(jac_rhs_evals, impl.jac_rhs_evals);
    std::swap(blas_factor_base, impl.blas_factor_base);
}

class CvodeSimulator::Impl::HeldMarch::OnTheSimulator {
  public:
    explicit OnTheSimulator(HeldMarch &march) : march_(march) {
        march_.counts_.exchange(march_.impl_);
    }
    ~OnTheSimulator() { march_.counts_.exchange(march_.impl_); }
    OnTheSimulator(const OnTheSimulator &) = delete;
    OnTheSimulator &operator=(const OnTheSimulator &) = delete;

  private:
    HeldMarch &march_;
};

CvodeSimulator::Impl::HeldMarch::HeldMarch(Impl &impl, std::shared_ptr<const HeldPlan> plan,
                                           double end, std::shared_ptr<const SolverOptions> opts,
                                           const std::vector<double> &x,
                                           const NetworkModel::EventCarry *before)
    : impl_(impl), plan_(std::move(plan)), opts_(std::move(opts)), t_out_{0.0, end},
      user_data_{&impl.model}, rows_(impl.model.n_species()) {
    const OnTheSimulator here(*this);
    set_up(x, before);
    parts_->integrator().take_single_steps();
    loop_.emplace(parts_->integrator(), parts_->host(), *plan_, t_out_);
    loop_->begin();
    own_ = parts_->branches();
}

CvodeSimulator::Impl::HeldMarch::~HeldMarch() = default;

// As run_held_columns sets up a run.
void CvodeSimulator::Impl::HeldMarch::set_up(const std::vector<double> &x,
                                             const NetworkModel::EventCarry *before) {
    NetworkModel &model = impl_.model;
    const int ns = model.n_species();
    const SpeciesAt start(model, x);
    if (!plan_->branches.empty())
        model.set_branch_values(plan_->branches);
    impl_.begin_solver_calls();
    impl_.run_rtol = opts_->rtol;
    impl_.run_atol = opts_->atol;
    impl_.run_atol_vec = opts_->atol_vec;
    impl_.run_reads_clock_known = -1;
    impl_.run_t_start = 0.0;
    impl_.run_span = end();

    TimeSpec times;
    times.t_start = 0.0;
    times.t_end = end();
    times.sample_times = t_out_;
    impl_.create_cvode_core(times, *opts_, ns, opts_->rtol, opts_->atol, opts_->atol_vec,
                            opts_->max_steps, ctx_, y_, cvode_mem_, user_data_, codegen_param_buf_);
    user_data_.budget = budget_;
    user_data_.event_dormant = nullptr;
    impl_.start_clamp_kept(*opts_, user_data_);
    impl_.run_cvode_mem = cvode_mem_;
    if (opts_->quiet_solver_errors) {
        SUNLogger logger = nullptr;
        if (SUNContext_GetLogger(ctx_, &logger) == SUN_SUCCESS && logger != nullptr)
            SUNLogger_SetErrorFilename(logger, null_device);
    }
    impl_.validate_jacobian_option(*opts_, user_data_);
    const bool sparse = impl_.choose_use_sparse(*opts_, ns);
    impl_.setup_linsol_and_jac(cvode_mem_, ctx_, y_, A_, LS_, *opts_, user_data_, sparse, ns,
                               impl_.choose_linear_solver_kind(sparse, *opts_, ns));
    impl_.begin_held_columns_records(x.data(), ns);

    const HeldSolver solver{cvode_mem_,
                            ctx_,
                            y_,
                            LS_,
                            user_data_,
                            codegen_param_buf_,
                            opts_->rtol,
                            opts_->atol,
                            opts_->atol_vec,
                            std::max(1, opts_->max_steps)};
    parts_.emplace(impl_, solver, *plan_, *opts_, 0.0, t_out_, budget_, rows_, before);
}

bool CvodeSimulator::Impl::HeldMarch::step(double tout) {
    const OnTheSimulator here(*this);
    stepped_ = true;
    const bool reached = loop_->step(std::min(tout, end()));
    own_ = parts_->branches();
    return reached;
}

void CvodeSimulator::Impl::HeldMarch::restart() {
    const OnTheSimulator here(*this);
    CvodesIntegrator &integ = parts_->integrator();
    integ.restart(integ.time(), integ.state(), nullptr);
}

void CvodeSimulator::Impl::HeldMarch::set_branches(const std::vector<double> &values) {
    parts_->branches() = values;
    impl_.model.set_branch_values(values);
    parts_->integrator().parameters_changed();
}

// The plan gives each switch's value past each instant, whatever it was before, so the values the
// scheduled switches hold together after an instant are the plan's alone.
const CvodeSimulator::Impl::HeldMarch::Ahead &CvodeSimulator::Impl::HeldMarch::ahead() {
    if (ahead_.has_value())
        return *ahead_;
    Ahead &out = ahead_.emplace();
    std::map<int, std::size_t> place;
    for (const HeldInstant &in : plan_->instants)
        for (const HeldFlip &fl : in.flips)
            if (fl.in_rhs)
                place.emplace(fl.slot, 0);
    std::vector<double> now;
    for (auto &[slot, at] : place) {
        at = out.slots.size();
        out.slots.push_back(slot);
        now.push_back(plan_->branches[static_cast<std::size_t>(slot)]);
    }
    std::map<std::vector<double>, std::size_t> seen;
    for (const HeldInstant &in : plan_->instants) {
        bool any = false;
        for (const HeldFlip &fl : in.flips)
            if (fl.in_rhs) {
                now[place[fl.slot]] = fl.value;
                any = true;
            }
        if (!any)
            continue;
        const auto [it, is_new] = seen.emplace(now, out.values.size());
        if (!is_new) {
            out.values[it->second].second = in.t;
        } else if (out.values.size() < kMostAhead) {
            out.values.emplace_back(now, in.t);
        } else {
            out.too_many = true;
            break;
        }
    }
    return out;
}

const std::vector<int> &CvodeSimulator::Impl::HeldMarch::scheduled_slots() { return ahead().slots; }

std::optional<std::vector<const std::vector<double> *>>
CvodeSimulator::Impl::HeldMarch::values_after(double t) {
    const Ahead &all = ahead();
    if (all.too_many)
        return std::nullopt;
    std::vector<const std::vector<double> *> out;
    for (const auto &[values, last] : all.values)
        if (last > t)
            out.push_back(&values);
    return out;
}

// ─── The solver's integrator ────────────────────────────────────────────────

// Marches one after another, where the solver writes a state of its own or goes past the end of
// one: each on its own clock, whose 0 is at offset_ on the solver's.
class CvodeSimulator::Impl::HeldStepper final : public SteadyStepper {
  public:
    HeldStepper(HeldMarchEngine &engine, const SteadyStateOptions &opts, bool quiet)
        : engine_(engine), opts_(opts), quiet_(quiet),
          x_(static_cast<std::size_t>(engine.impl_.model.n_species())) {
        engine_.impl_.model.get_state_into(x_.data());
        march_ = engine_.start(x_, opts_, quiet_, /*slides_on=*/true);
        stood_at_ = engine_.generation_;
    }

    double time() const override { return offset_ + march_->time(); }
    double *state() override { return x_.data(); }
    void stop_at(double t) override { t_stop_ = t; }

    Step step() override {
        Step took = Step::Failed;
        unless_it_gives_up([&] {
            if (t_stop_ - offset_ > march_->end() && march_->time() >= march_->end()) {
                stand_on_its_own();
                start_over(/*slides_on=*/true);
            }
            stand_on_its_own();
            const long crossings = march_->crossings();
            const bool reached = march_->step(t_stop_ - offset_);
            took = reached && !(time() < t_stop_)    ? Step::Stop
                   : march_->crossings() > crossings ? Step::Root
                                                     : Step::Took;
        });
        read_the_state();
        return took;
    }

    bool restart() override {
        return unless_it_gives_up([&] {
            stand_on_its_own();
            march_->restart();
        });
    }
    bool put_back() override {
        return unless_it_gives_up([&] { start_over(/*slides_on=*/false); });
    }

    // The march has restarted on the crossing already, and refuses by name a run of them that does
    // not end (contract D6).
    bool restart_on_root() override {
        ++roots_;
        return true;
    }
    int roots() const override { return roots_; }
    bool roots_dropped() const override { return false; }
    // Each crossing has restarted it, so it has no history across one.
    bool stall_is_a_failure() const override { return false; }
    long scheduled_taken() const override { return scheduled_before_ + march_->instants(); }

    long steps() const override { return steps_before_ + march_->steps(); }
    long rhs_evals() const override { return rhs_evals_before_ + march_->rhs_evals(); }

    void allow_error_test_failures(int n) override {
        error_test_failures_ = n;
        march_->allow_error_test_failures(n);
    }
    // The march's right-hand side is the time course's.
    void clamp_nonfinite() override {}

  private:
    // Has the solver's evaluations read the branches this march is on.
    void stand_on_its_own() {
        if (stood_at_ != engine_.generation_)
            engine_.stand_on(march_, march_->own_branches());
    }

    void read_the_state() {
        const double *x = march_->state();
        std::copy(x, x + x_.size(), x_.begin());
        engine_.note_a_step(march_);
        stood_at_ = engine_.generation_;
    }

    // A march from x_.
    void start_over(bool slides_on) {
        std::shared_ptr<HeldMarch> next = engine_.start(x_, opts_, quiet_, slides_on);
        stood_at_ = engine_.generation_;
        if (next == march_)
            return;
        offset_ = time();
        steps_before_ += march_->steps();
        rhs_evals_before_ += march_->rhs_evals();
        scheduled_before_ += march_->instants();
        march_ = std::move(next);
        if (error_test_failures_ > 0)
            march_->allow_error_test_failures(error_test_failures_);
    }

    HeldMarchEngine &engine_;
    const SteadyStateOptions &opts_;
    const bool quiet_;
    std::vector<double> x_;
    std::shared_ptr<HeldMarch> march_;
    std::uint64_t stood_at_ = 0; // the engine's generation as this last left it
    double offset_ = 0.0;
    double t_stop_ = 0.0;
    int roots_ = 0;
    int error_test_failures_ = 0;
    // Of the marches before this one.
    long steps_before_ = 0;
    long rhs_evals_before_ = 0;
    long scheduled_before_ = 0;
};

// ─── The branches the solver reads ──────────────────────────────────────────

std::unique_ptr<SteadyStepper>
CvodeSimulator::Impl::HeldMarchEngine::stepper(const SteadyStateOptions &opts, bool quiet) {
    return std::make_unique<HeldStepper>(*this, opts, quiet);
}

std::shared_ptr<const SolverOptions>
CvodeSimulator::Impl::HeldMarchEngine::settings(const SteadyStateOptions &opts, bool quiet) {
    // The right-hand side and the solver are the same all through one solve.
    const std::string jacobian = opts.jacobian == "jax" ? "fd" : opts.jacobian;
    if (settings_ != nullptr && settings_->rtol == opts.rtol && settings_->atol == opts.atol &&
        settings_->atol_vec == opts.atol_vec &&
        settings_->atol_track_decades == opts.atol_track_decades &&
        settings_->max_steps == opts.max_steps && settings_->jacobian == jacobian &&
        settings_->quiet_solver_errors == quiet)
        return settings_;
    auto run = std::make_shared<SolverOptions>();
    run->rtol = opts.rtol;
    run->atol = opts.atol;
    run->atol_vec = opts.atol_vec;
    run->atol_track_decades = opts.atol_track_decades;
    run->max_steps = opts.max_steps;
    run->jacobian = jacobian;
    run->force_dense_linear_solver = opts.force_dense_linear_solver;
    run->force_sparse_linear_solver = opts.force_sparse_linear_solver;
    run->codegen_so_path = opts.codegen_so_path;
    run->codegen_c_source = opts.codegen_c_source;
    run->quiet_solver_errors = quiet;
    settings_ = std::move(run);
    return settings_;
}

std::shared_ptr<CvodeSimulator::Impl::HeldMarch> CvodeSimulator::Impl::HeldMarchEngine::start(
    const std::vector<double> &x, const SteadyStateOptions &opts, bool quiet, bool slides_on) {
    const std::shared_ptr<const SolverOptions> run = settings(opts, quiet);
    const bool slides = slides_on && sliding();
    if (on_ != nullptr && !on_->stepped() && &on_->options() == run.get() && starts_from_ == x &&
        slides == sliding()) {
        stand_on(on_, on_->own_branches());
        return on_;
    }
    NetworkModel::EventCarry before;
    if (slides) {
        before.valid = true;
        on_->slides()->leave_to_the_next(before);
    }
    // Twice as long as one march of the solver's: a ladder's go on where the last one ended.
    const double end = 2.0 * opts.max_time;
    std::shared_ptr<const HeldPlan> plan;
    try {
        plan = plan_from_(x, end);
    } catch (...) {
        throw RunRefused{std::current_exception()};
    }
    std::shared_ptr<HeldMarch> march;
    const bool started = unless_it_gives_up([&] {
        march = std::make_shared<HeldMarch>(impl_, std::move(plan), end, run, x,
                                            slides ? &before : nullptr);
    });
    if (!started)
        throw std::runtime_error("the integrator could not be started (steady_state)");
    on_ = std::move(march);
    changes_ = on_->crossings() + on_->instants();
    ++generation_;
    starts_from_ = x;
    return on_;
}

void CvodeSimulator::Impl::HeldMarchEngine::note_a_step(const std::shared_ptr<HeldMarch> &march) {
    if (on_ == march && march->crossings() + march->instants() == changes_)
        return;
    on_ = march;
    changes_ = march->crossings() + march->instants();
    ++generation_;
}

void CvodeSimulator::Impl::HeldMarchEngine::stand_on(const std::shared_ptr<HeldMarch> &march,
                                                     const std::vector<double> &branches) {
    on_ = march;
    changes_ = march->crossings() + march->instants();
    on_->set_branches(std::vector<double>(branches)); // a copy: they can be the march's own
    ++generation_;
}

bool CvodeSimulator::Impl::HeldMarchEngine::On::same_branches(const Standing &other) const {
    return same_values(branches, static_cast<const On &>(other).branches);
}

std::shared_ptr<const SteadyMarchEngine::Standing>
CvodeSimulator::Impl::HeldMarchEngine::standing() const {
    auto at = std::make_shared<On>();
    at->march = on_;
    if (on_ != nullptr)
        at->branches = on_->branches();
    return at;
}

void CvodeSimulator::Impl::HeldMarchEngine::stand(const std::shared_ptr<const Standing> &at) {
    const auto &to = static_cast<const On &>(*at);
    if (to.march == nullptr || (to.march == on_ && same_values(to.branches, on_->branches())))
        return;
    stand_on(to.march, to.branches);
}

void CvodeSimulator::Impl::HeldMarchEngine::stand_at_start(const double *y,
                                                           const SteadyStateOptions &opts,
                                                           bool quiet) {
    start(std::vector<double>(y, y + impl_.model.n_species()), opts, quiet, /*slides_on=*/false);
}

void CvodeSimulator::Impl::HeldMarchEngine::flows(const double *y, double *f) {
    on_->slides()->flows(0.0, y, f);
}

double CvodeSimulator::Impl::HeldMarchEngine::tolerance_of(int r, const double *y) {
    std::vector<int> species;
    std::vector<double> gx;
    double gt = 0.0;
    on_->host().eval_root_grad(r, 0.0, y, species, gx, gt, false);
    return on_->host().root_tolerance(r, y, species, gx);
}

// As AsWritten::set and the start of a run set them, a switch at a time until none moves.
void CvodeSimulator::Impl::HeldMarchEngine::set_by_signs(const double *y, bool as_written) {
    const HeldPlan &plan = on_->plan();
    held::Host &host = on_->host();
    const HeldSlides *slides = on_->slides();
    std::vector<double> u;
    // Whether the state is on the surface next to it, to within the root finder's tolerance, and
    // slot `sl` holds one of the values it has there.
    const auto on_either_side = [&](int r, const HeldRootSlot &sl, double scale) {
        const HeldRoot &root = plan.roots[static_cast<std::size_t>(r)];
        const double g = u[static_cast<std::size_t>(r)];
        double boundary = 0.0;
        if (!std::isfinite(g) || !held::nearest_surface(root, g, boundary))
            return false;
        double below = 0.0;
        double on = 0.0;
        double above = 0.0;
        held::slot_values_at_boundary(sl, boundary, scale, below, on, above);
        const double now = host.branch(sl.slot);
        if (!held::same_value(now, below) && !held::same_value(now, on) &&
            !held::same_value(now, above))
            return false;
        return std::fabs(g - boundary) <= tolerance_of(r, y);
    };
    const std::size_t passes =
        plan.dependents.size() + static_cast<std::size_t>(host.n_roots()) + 1;
    for (std::size_t pass = 0; pass < passes; ++pass) {
        bool rhs = false;
        bool changed = host.update_dependents(0.0, y, rhs);
        host.eval_roots(0.0, y, u);
        std::vector<HeldFlip> flips;
        for (int r = 0; r < host.n_roots(); ++r) {
            if (slides != nullptr && slides->on(r))
                continue; // its slots hold what its conditions give on it
            const HeldRoot &root = plan.roots[static_cast<std::size_t>(r)];
            for (std::size_t j = 0; j < root.slots.size(); ++j) {
                const HeldRootSlot &sl = root.slots[j];
                const double scale = host.eval_roundn_scale(r, static_cast<int>(j), 0.0, y);
                const double want = held::slot_value_at(sl, u[static_cast<std::size_t>(r)], scale);
                if (held::same_value(want, host.branch(sl.slot)) ||
                    (!as_written && sl.in_rhs && on_either_side(r, sl, scale)))
                    continue;
                flips.push_back(HeldFlip{sl.slot, want, sl.in_rhs, {}, {}});
            }
        }
        if (!flips.empty()) {
            host.row_branches(flips);
            changed = true;
        }
        if (!changed)
            return;
    }
}

bool CvodeSimulator::Impl::HeldMarchEngine::agree_at(const double *y) {
    if (on_ == nullptr || sliding())
        return true;
    const std::vector<double> before = on_->branches();
    set_by_signs(y, /*as_written=*/false);
    const std::vector<double> &now = on_->branches();
    if (same_values(before, now))
        return true;
    ++generation_;
    const auto moved = [&](int slot) {
        const auto k = static_cast<std::size_t>(slot);
        return !held::same_value(before[k], now[k]);
    };
    const HeldPlan &plan = on_->plan();
    return std::none_of(plan.dependents.begin(), plan.dependents.end(),
                        [&](const HeldDependent &d) { return d.in_rhs && moved(d.slot); }) &&
           std::none_of(plan.roots.begin(), plan.roots.end(), [&](const HeldRoot &root) {
               return std::any_of(root.slots.begin(), root.slots.end(),
                                  [&](const HeldRootSlot &s) { return s.in_rhs && moved(s.slot); });
           });
}

bool CvodeSimulator::Impl::HeldMarchEngine::on_all_ahead(const double *y,
                                                         const std::function<bool()> &holds) {
    if (on_ == nullptr || on_->plan().instants.empty())
        return true;
    const auto ahead = on_->values_after(on_->time());
    if (!ahead.has_value())
        return false;
    if (ahead->empty())
        return true;
    // A slide holds on the branches it began on: what it does on others is a run's to find.
    if (sliding())
        return false;
    const std::shared_ptr<const Standing> back = standing();
    struct StandBack {
        HeldMarchEngine &engine;
        const std::shared_ptr<const Standing> &at;
        ~StandBack() { engine.stand(at); }
    } stand_back{*this, back};
    const std::vector<double> now = on_->branches();
    const std::vector<int> &slots = on_->scheduled_slots();
    for (const std::vector<double> *values : *ahead) {
        std::vector<double> then = now;
        for (std::size_t k = 0; k < slots.size(); ++k)
            then[static_cast<std::size_t>(slots[k])] = (*values)[k];
        if (same_values(then, now))
            continue;
        on_->set_branches(then);
        ++generation_;
        agree_at(y);
        if (!holds())
            return false;
    }
    return true;
}

const double *
CvodeSimulator::Impl::HeldMarchEngine::outputs(const double *y, std::size_t n,
                                               const std::function<const double *()> &read) {
    if (on_ == nullptr)
        return read();
    const std::vector<double> back = on_->branches();
    set_by_signs(y, /*as_written=*/true);
    ++generation_;
    const double *values = sliding() ? on_->slides()->outputs(0.0, y, n, read) : read();
    if (values != nullptr) {
        outputs_.assign(values, values + n);
        values = outputs_.data();
    }
    on_->set_branches(back);
    ++generation_;
    return values;
}

// A rate that reads a switch reads what the switch's surface does, and what the surfaces of the
// switches that one reads do.
void CvodeSimulator::Impl::HeldMarchEngine::add_reads(
    std::vector<std::vector<int>> &read_by) const {
    if (on_ == nullptr)
        return;
    const std::vector<HeldRoot> &roots = on_->plan().roots;
    std::map<int, std::size_t> of_slot;
    for (std::size_t r = 0; r < roots.size(); ++r)
        for (const HeldRootSlot &sl : roots[r].slots)
            of_slot.emplace(sl.slot, r);
    for (const HeldRoot &root : roots) {
        std::set<int> species;
        const auto add = [&](const HeldRoot &r) {
            for (const HeldPartial &gx : r.gx)
                species.insert(gx.species);
        };
        add(root);
        for (const int slot : root.reads_slots)
            if (const auto it = of_slot.find(slot); it != of_slot.end())
                add(roots[it->second]);
        for (const HeldRootSlot &sl : root.slots)
            for (const int i : sl.affects) {
                std::vector<int> &reads = read_by[static_cast<std::size_t>(i)];
                reads.insert(reads.end(), species.begin(), species.end());
            }
    }
}

// ─── The surfaces a steady state is on ──────────────────────────────────────

std::vector<int> CvodeSimulator::Impl::HeldMarchEngine::surfaces_at(const double *y, bool in_rhs) {
    std::vector<int> out;
    if (on_ == nullptr)
        return out;
    held::Host &host = on_->host();
    std::vector<double> u;
    host.eval_roots(0.0, y, u);
    for (int r = 0; r < host.n_roots(); ++r) {
        const HeldRoot &root = on_->plan().roots[static_cast<std::size_t>(r)];
        const bool read = std::any_of(root.slots.begin(), root.slots.end(),
                                      [](const HeldRootSlot &sl) { return sl.in_rhs; });
        const double g = u[static_cast<std::size_t>(r)];
        double boundary = 0.0;
        if (read != in_rhs || !std::isfinite(g) || !held::nearest_surface(root, g, boundary))
            continue;
        std::vector<double> gx;
        surface(r, y, &gx);
        double terms = std::fabs(boundary);
        for (std::size_t i = 0; i < gx.size(); ++i)
            terms += std::fabs(gx[i] * y[i]);
        const double off = std::fabs(g - boundary);
        // Past it: a switch the right-hand side reads is on its other side.
        const auto past = [&] {
            for (std::size_t j = 0; j < root.slots.size(); ++j) {
                const HeldRootSlot &sl = root.slots[j];
                const double scale = host.eval_roundn_scale(r, static_cast<int>(j), 0.0, y);
                if (sl.in_rhs &&
                    !held::same_value(held::slot_value_at(sl, g, scale), host.branch(sl.slot)))
                    return off <= tolerance_of(r, y);
            }
            return false;
        };
        if (off <= kOnToRounding * terms || (in_rhs && past()))
            out.push_back(r);
    }
    return out;
}

double CvodeSimulator::Impl::HeldMarchEngine::surface(int r, const double *y,
                                                      std::vector<double> *gradient) {
    held::Host &host = on_->host();
    if (gradient != nullptr) {
        std::vector<int> species;
        std::vector<double> gx;
        double gt = 0.0;
        host.eval_root_grad(r, 0.0, y, species, gx, gt, false);
        gradient->assign(static_cast<std::size_t>(impl_.model.n_species()), 0.0);
        for (std::size_t k = 0; k < species.size(); ++k)
            (*gradient)[static_cast<std::size_t>(species[k])] = gx[k];
    }
    std::vector<double> u;
    host.eval_roots(0.0, y, u);
    return u[static_cast<std::size_t>(r)];
}

void CvodeSimulator::Impl::HeldMarchEngine::stand_beside(int r, const double *y, bool above) {
    const HeldRoot &root = on_->plan().roots[static_cast<std::size_t>(r)];
    held::Host &host = on_->host();
    double boundary = 0.0;
    held::nearest_surface(root, surface(r, y, nullptr), boundary);
    std::vector<HeldFlip> flips;
    for (std::size_t j = 0; j < root.slots.size(); ++j) {
        const HeldRootSlot &sl = root.slots[j];
        double low = 0.0;
        double on = 0.0;
        double high = 0.0;
        held::slot_values_at_boundary(
            sl, boundary, host.eval_roundn_scale(r, static_cast<int>(j), 0.0, y), low, on, high);
        flips.push_back(HeldFlip{sl.slot, above ? high : low, sl.in_rhs, {}, {}});
    }
    host.row_branches(flips);
    bool rhs = false;
    host.update_dependents(0.0, y, rhs);
    ++generation_;
}

std::string CvodeSimulator::Impl::HeldMarchEngine::name(int r) const {
    std::vector<int> slots;
    for (const HeldRootSlot &sl : on_->plan().roots[static_cast<std::size_t>(r)].slots)
        slots.push_back(sl.slot);
    return held_slots_text(slots);
}

std::string CvodeSimulator::Impl::HeldMarchEngine::name_of_the_slide() const {
    std::vector<int> slots;
    for (std::size_t r = 0; r < on_->plan().roots.size(); ++r)
        if (on_->slides()->on(static_cast<int>(r)))
            for (const HeldRootSlot &sl : on_->plan().roots[r].slots)
                slots.push_back(sl.slot);
    return held_slots_text(slots);
}

// ─── The solve ──────────────────────────────────────────────────────────────

SteadyStateResult CvodeSimulator::steady_state_held(const SteadyStateOptions &opts,
                                                    const HeldPlanFrom &plan_from) {
    Impl::HeldMarchEngine engine(*impl_, plan_from);
    SteadyStateOptions held = opts;
    held.march_engine = &engine;
    try {
        return find_steady_state(impl_->model, held);
    } catch (const RunRefused &refusal) {
        std::rethrow_exception(refusal.why);
    }
}

} // namespace bngsim
