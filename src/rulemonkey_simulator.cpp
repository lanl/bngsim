// bngsim/src/rulemonkey_simulator.cpp — RuleMonkey simulator wrapper

#include "bngsim/rulemonkey_simulator.hpp"
#include "bng2_operators.hpp"
#include "bngsim/c_locale_numbers.hpp"
#include "bngsim/wallclock.hpp"
#include "seed_count_rounding.hpp" // round_half_up_count — the GH #51 policy
#include "tfun_paths.hpp"

#include <rulemonkey/simulator.hpp>
#include <rulemonkey/types.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bngsim {

namespace {

// Build a CancelCallback that returns `false` (= cancel) once the
// WallClockBudget is exhausted. Returns an empty std::function when the
// budget is disabled so the upstream engine's no-callback fast path is
// preserved verbatim (one extra branch per 1024-event stride otherwise).
// Captures by value so the lambda owns its own clock snapshot — the
// caller's budget can go out of scope safely.
rulemonkey::CancelCallback make_cancel_callback(const WallClockBudget &budget) {
    if (!budget.active()) {
        return {};
    }
    return [budget]() noexcept { return budget.elapsed() <= budget.limit_seconds(); };
}

// RuleMonkey ends each refusal with advice for its command-line driver,
// "Pass --ignore-unsupported to run anyway ...", an option bngsim does not
// offer. That last sentence is dropped, and reject_unsupported_errors says
// bngsim's own way out once, at the end.
std::string without_driver_advice(const std::string &text) {
    std::size_t end = text.find("Pass --ignore-unsupported");
    if (end == std::string::npos) {
        return text;
    }
    while (end > 0 && text[end - 1] == ' ') {
        --end;
    }
    return text.substr(0, end);
}

std::string
unsupported_feature_summary(const std::vector<rulemonkey::UnsupportedFeature> &features) {
    std::ostringstream os;
    bool first = true;
    for (const auto &feature : features) {
        if (feature.severity != rulemonkey::Severity::Error) {
            continue;
        }
        if (!first) {
            os << "; ";
        }
        first = false;
        os << feature.element << ": " << without_driver_advice(feature.feature);
    }
    return os.str();
}

void reject_unsupported_errors(const rulemonkey::RuleMonkeySimulator &sim) {
    std::string errors = unsupported_feature_summary(sim.unsupported_features());
    if (!errors.empty()) {
        throw std::runtime_error("RuleMonkey cannot honor this BNG XML: " + errors +
                                 " Simulate it with method='ode' or method='ssa' on the "
                                 "network BNG2.pl generates, or with method='nf' where "
                                 "NFsim runs it.");
    }
}

std::vector<double> uniform_time_labels(double t_start, double t_end, int n_points) {
    std::vector<double> labels(n_points);
    const double dt = (n_points > 1) ? (t_end - t_start) / (n_points - 1) : 0.0;
    for (int i = 0; i < n_points; ++i) {
        labels[i] = t_start + i * dt;
    }
    if (n_points > 1)
        labels.back() = t_end; // as TimeSpec::output_times() (issue #693)
    return labels;
}

int rulemonkey_interval_count(int bngsim_n_points) {
    if (bngsim_n_points < 1) {
        throw std::runtime_error("RuleMonkeySimulator: n_points must be positive");
    }
    return bngsim_n_points - 1;
}

Result convert_rulemonkey_result(const rulemonkey::Result &rm_result,
                                 const std::vector<double> *time_labels = nullptr) {
    const int n_times = static_cast<int>(rm_result.n_times());
    const int n_obs = static_cast<int>(rm_result.n_observables());
    const int n_funcs = static_cast<int>(rm_result.n_functions());

    if (time_labels && static_cast<int>(time_labels->size()) != n_times) {
        throw std::runtime_error("RuleMonkey result conversion received mismatched time labels");
    }
    if (static_cast<int>(rm_result.observable_data.size()) != n_obs) {
        throw std::runtime_error("RuleMonkey result has inconsistent observable_data shape");
    }
    if (static_cast<int>(rm_result.function_data.size()) != n_funcs) {
        throw std::runtime_error("RuleMonkey result has inconsistent function_data shape");
    }
    if (!time_labels && static_cast<int>(rm_result.time.size()) != n_times) {
        throw std::runtime_error("RuleMonkey result has inconsistent time shape");
    }

    Result result;
    result.allocate(n_times, /*n_species=*/0, n_obs);
    result.set_observable_names(rm_result.observable_names);
    // BNGL `begin functions` globals (Clusters(), pre1_dose(), ...) are the
    // quantities PyBNF fits against. RuleMonkey 3.2.0 reports them on Result
    // alongside the observables; surface them as bngsim Result expression
    // columns, parallel to the NFsim backend's global/composite function
    // columns. function_names omits local (molecule-scoped) functions, which
    // have no scalar value.
    result.set_expression_names(rm_result.function_names);

    std::vector<double> obs_buf(n_obs, 0.0);
    std::vector<double> func_buf(n_funcs, 0.0);
    for (int i = 0; i < n_times; ++i) {
        for (int j = 0; j < n_obs; ++j) {
            if (static_cast<int>(rm_result.observable_data[j].size()) != n_times) {
                throw std::runtime_error("RuleMonkey result has ragged observable_data columns");
            }
            obs_buf[j] = rm_result.observable_data[j][i];
        }
        for (int j = 0; j < n_funcs; ++j) {
            if (static_cast<int>(rm_result.function_data[j].size()) != n_times) {
                throw std::runtime_error("RuleMonkey result has ragged function_data columns");
            }
            func_buf[j] = rm_result.function_data[j][i];
        }
        const double t = time_labels ? (*time_labels)[i] : rm_result.time[i];
        result.record(i, t, nullptr, obs_buf.data());
        result.record_expressions(i, func_buf.data());
    }

    // Events since the run or the session began, so a session segment reports
    // the session's running total (richardposner/RuleMonkey#93), as an NFsim
    // session's global event counter does.
    result.solver_stats().n_steps = static_cast<int>(rm_result.event_count);
    result.solver_stats().n_rhs_evals = static_cast<int>(rm_result.event_count);
    return result;
}

// RuleMonkey puts the seed state at ts.t_start on the model's clock
// (richardposner/RuleMonkey#98), so a run on model time is handed through as
// is: it starts from the initial state at t_start and never sees [0, t_start]
// (issue #703), and a rate law that reads time() reads absolute model time, as
// ode and ssa do (issue #1022). Since 3.12.0 RuleMonkey places its events, and
// its panels for a rate that reads the clock, on the time elapsed since each
// call starts (richardposner/RuleMonkey#110), so a large t_start no longer
// rounds its waiting times away (issue #1063). A model that reads no clock
// cannot tell model time from time elapsed since t_start, and is run on the
// latter, shifted to t_start -> 0 and labelled back, which is the run 3.10.1
// gave. NFsim stays on elapsed time, BNG2.pl's simulate_nf semantics.
rulemonkey::TimeSpec to_rulemonkey_times(const TimeSpec &times, bool model_time) {
    rulemonkey::TimeSpec rm_times;
    const double t0 = model_time ? 0.0 : times.t_start;
    rm_times.t_start = times.t_start - t0;
    rm_times.t_end = times.t_end - t0;
    if (!times.sample_times.empty()) {
        // Explicit, possibly non-uniform output instants (GH #169). Upstream
        // RuleMonkey #16 records at exactly these times in a single run_ssa pass
        // and ignores n_points when sample_times is set, so pass the sorted list
        // through and leave n_points at its default. The Python layer guarantees
        // sample_times[0] == t_start and t_end == the largest sample time, which
        // satisfies upstream's "t_end bounds the SSA loop" contract.
        rm_times.sample_times.reserve(times.sample_times.size());
        for (double t : times.sample_times)
            rm_times.sample_times.push_back(t - t0);
    } else {
        rm_times.n_points = rulemonkey_interval_count(times.n_points);
    }
    return rm_times;
}

void require_finite_span(const char *where, double t_from, double t_to) {
    if (!std::isfinite(t_from) || !std::isfinite(t_to)) {
        std::ostringstream os;
        os << std::setprecision(17) << where << ": t_start and t_end must be finite, got " << t_from
           << " and " << t_to;
        throw std::runtime_error(os.str());
    }
}

// The tolerance upstream's session simulate() allows between a segment's start
// and the session clock (RuleMonkeySimulator::simulate in
// third_party/rulemonkey/cpp/rulemonkey/simulator.cpp). RuleMonkeySession uses
// the same one to decide whether a segment starts on the session clock.
bool on_session_clock(double t, double session_t) {
    return std::fabs(t - session_t) <= 1e-9 * std::max(1.0, std::fabs(session_t));
}

// The XML RuleMonkey loads for the one the user gave: that file, or while this
// lives a temp copy with BNG2.pl's operators `**`, `!`, `~` and `~=` as the
// engine writes them. RuleMonkey reads the file once, as it loads.
class RespelledXml {
  public:
    explicit RespelledXml(const std::string &xml_path) : to_load_(xml_path) {
        std::optional<std::filesystem::path> copy;
        try {
            copy = bng2::write_respelled_xml(xml_path, bng2::XmlReader::kRuleMonkey);
        } catch (const bng2::OperatorError &e) {
            // As RuleMonkey starts what it says of an XML it cannot read.
            throw std::runtime_error(std::string("XML: ") + e.what());
        }
        if (!copy) {
            return;
        }
        keep(*copy);
        // RuleMonkey looks for a table function's relative `file=` beside the
        // XML and then one directory up, neither of which the copy is in.
        const auto dir = std::filesystem::absolute(xml_path).parent_path();
        if (auto absolute = tfunpath::write_tfun_absolute_xml(copy->string(), dir, dir / "..")) {
            keep(*absolute);
        }
    }
    ~RespelledXml() {
        for (const auto &copy : copies_) {
            std::error_code ec;
            std::filesystem::remove(copy, ec);
        }
    }
    RespelledXml(const RespelledXml &) = delete;
    RespelledXml &operator=(const RespelledXml &) = delete;
    const std::string &to_load() const { return to_load_; }

  private:
    void keep(const std::filesystem::path &copy) {
        copies_.push_back(copy);
        to_load_ = copy.string();
    }
    std::string to_load_;
    std::vector<std::filesystem::path> copies_;
};

} // namespace

struct RuleMonkeySimulator::Impl {
    explicit Impl(std::string path) : xml_path(std::move(path)) {
        {
            // RuleMonkey's loader reads TFUN values and symmetry factors with
            // std::stod: under a decimal-comma LC_NUMERIC a table's 0.5 read 0,
            // and the run went on with no error (#1235).
            const ScopedCNumericLocale c_numbers;
            const RespelledXml xml(xml_path);
            sim = std::make_unique<rulemonkey::RuleMonkeySimulator>(xml.to_load(),
                                                                    rulemonkey::Method::NfExact);
        }
        reject_unsupported_errors(*sim);
        apply_seed_rounding();
    }

    // Round every fractional seed-species amount half-up, so RuleMonkey's
    // truncating instantiation matches bngsim's cold-start seed policy — 5.7
    // seeds 6 molecules, not 5 (GH #51).
    //
    // The engine already resolves each `<Species concentration=>` expression
    // against the current parameter overrides and reports the *real-valued*
    // result, so the policy is a pin on top of that number rather than a
    // rewrite of the XML the engine parses. Pins outrank the concentration
    // expression and deliberately survive `set_param`, so a stale pin would
    // shadow the very re-derivation an override is asking for: clear the
    // previous round first and re-derive from whatever the expressions now
    // resolve to. Call after anything that can move a seed amount.
    //
    // Keyed by `<Species id=>` because ids are unique where BNGL patterns need
    // not be (upstream resolves a key by pattern first, then by id; no `id` in
    // 223 corpus XMLs is also some other species' pattern).
    //
    // The caller's seed amounts (issue #1373) are pins of the same kind, so
    // they are laid down here too, on top of the rounding, or the clear would
    // drop them at the next set_param. Each is rounded half-up the same way,
    // and set_initial_amount refuses an id with no seed species, or an
    // amount that is negative or not finite.
    void apply_seed_rounding() {
        sim->clear_initial_amount_overrides();
        rounded_seeds.clear();
        const auto rows = sim->initial_species();
        auto note_rounded = [&](const std::string &id, const std::string &name, double amount,
                                bool set_by_caller) {
            rounded_seeds.push_back(
                {name.empty() ? id : name, amount,
                 static_cast<double>(bngsim::seedround::round_half_up_count(amount)),
                 set_by_caller});
        };
        for (const auto &row : rows) {
            if (auto pinned = species_amounts.find(row.id); pinned != species_amounts.end()) {
                // Laid down below; reported here, in the XML's order.
                if (std::isfinite(pinned->second) && pinned->second >= 0.0 &&
                    std::floor(pinned->second) != pinned->second) {
                    note_rounded(row.id, row.name, pinned->second, true);
                }
                continue;
            }
            // Fail-safe, matching the overlay this replaced: an amount that is
            // not a finite non-negative number is left for the engine to
            // reject or truncate as it sees fit.
            if (!std::isfinite(row.amount) || row.amount < 0.0 ||
                std::floor(row.amount) == row.amount) {
                continue;
            }
            note_rounded(row.id, row.name, row.amount, false);
            sim->set_initial_amount(
                row.id, static_cast<double>(bngsim::seedround::round_half_up_count(row.amount)));
        }
        for (const auto &[id, amount] : species_amounts) {
            const double count =
                std::isfinite(amount) && amount >= 0.0
                    ? static_cast<double>(bngsim::seedround::round_half_up_count(amount))
                    : amount;
            sim->set_initial_amount(id, count);
        }
    }

    // Seed amounts by <Species id=> (issue #1373).
    std::unordered_map<std::string, double> species_amounts;

    // The seed species apply_seed_rounding last rounded (issue #1954).
    std::vector<RoundedSeedAmount> rounded_seeds;

    std::string xml_path;
    std::unique_ptr<rulemonkey::RuleMonkeySimulator> sim;
    bool reads_clock = true; // see set_reads_clock
};

RuleMonkeySimulator::RuleMonkeySimulator(const std::string &xml_path)
    : impl_(std::make_unique<Impl>(xml_path)) {}

RuleMonkeySimulator::~RuleMonkeySimulator() = default;

Result RuleMonkeySimulator::run(const TimeSpec &times, uint64_t seed, double timeout_seconds) {
    WallClockBudget budget(timeout_seconds);
    try {
        // Both the uniform grid and explicit sample_times (GH #169) go through
        // upstream's stateless run(): RuleMonkey #16 honors TimeSpec::sample_times
        // in a single non-invasive run_ssa pass — output at exactly the requested
        // instants, bit-identical to the uniform grid where the two schedules
        // share a time, and event_count preserved. The recorder labels each row
        // with the requested time, so convert_rulemonkey_result needs no explicit
        // time labels and solver_stats().n_steps now reports for both paths.
        require_finite_span("RuleMonkeySimulator::run", times.t_start, times.t_end);
        auto rm_result = impl_->sim->run(to_rulemonkey_times(times, impl_->reads_clock), seed,
                                         make_cancel_callback(budget));
        // The requested instants themselves, as every other backend reports
        // them: upstream's grid, and elapsed time + t_start, can miss the last
        // by an ulp (issue #693).
        std::vector<double> labels = times.output_times();
        if (labels.size() != rm_result.time.size()) {
            labels.assign(rm_result.time.begin(), rm_result.time.end());
            if (!impl_->reads_clock) {
                for (double &t : labels)
                    t += times.t_start;
            }
        }
        return convert_rulemonkey_result(rm_result, &labels);
    } catch (const rulemonkey::Cancelled &) {
        // Upstream raises Cancelled iff our callback returned false, which it
        // does iff the WallClockBudget elapsed past the limit. Translate to
        // the typed bngsim exception that pybind11 maps to SimulationTimeout.
        throw TimeoutError(budget.limit_seconds(), budget.elapsed());
    }
}

void RuleMonkeySimulator::initialize(uint64_t seed, double t_start) {
    impl_->sim->initialize(seed, t_start);
}

void RuleMonkeySimulator::step_to(double time, double timeout_seconds) {
    WallClockBudget budget(timeout_seconds);
    const double now = impl_->sim->current_time();
    require_finite_span("RuleMonkeySimulator::step_to", now, time);
    try {
        impl_->sim->step_to(time, make_cancel_callback(budget));
    } catch (const rulemonkey::Cancelled &) {
        throw TimeoutError(budget.limit_seconds(), budget.elapsed());
    }
}

Result RuleMonkeySimulator::simulate(double t_start, double t_end, int n_points,
                                     double timeout_seconds,
                                     const std::vector<double> &sample_times) {
    WallClockBudget budget(timeout_seconds);
    const double internal_start = impl_->sim->current_time();
    const double origin = sample_times.empty() ? t_start : sample_times.front();
    // A segment that starts on the session clock runs on it as given, so a rate
    // law that reads time() reads the times the rows are labelled with (issue
    // #1022). One that starts elsewhere continues from the session clock by the
    // same span and is labelled with the caller's times, as it always has been:
    // the session clock is then not the labels' clock, which only a model that
    // reads the clock can tell, and RuleMonkeySession refuses such a segment
    // for one.
    const bool on_clock = on_session_clock(origin, internal_start);
    auto to_session = [&](double t) { return on_clock ? t : internal_start + (t - origin); };
    const double end = sample_times.empty() ? t_end : sample_times.back();
    require_finite_span("RuleMonkeySimulator::simulate", origin, end);

    try {
        if (!sample_times.empty()) {
            // Explicit output instants (GH #184) on a stateful session. Hand the
            // engine a TimeSpec carrying them, on the session clock: upstream's
            // session simulate(TimeSpec) records at exactly them in a single
            // run_ssa pass (RuleMonkey #16), continuing from the current session
            // state, bit-identical to the uniform grid where the two schedules
            // share a time. The Result is labelled with the caller's
            // sample_times.
            rulemonkey::TimeSpec rm_ts;
            rm_ts.sample_times.reserve(sample_times.size());
            for (double t : sample_times) {
                rm_ts.sample_times.push_back(to_session(t));
            }
            rm_ts.t_start = rm_ts.sample_times.front();
            rm_ts.t_end = rm_ts.sample_times.back();
            auto rm_result = impl_->sim->simulate(rm_ts, make_cancel_callback(budget));
            return convert_rulemonkey_result(rm_result, &sample_times);
        }

        auto rm_result =
            impl_->sim->simulate(to_session(t_start), to_session(t_end),
                                 rulemonkey_interval_count(n_points), make_cancel_callback(budget));
        auto labels = uniform_time_labels(t_start, t_end, n_points);
        return convert_rulemonkey_result(rm_result, &labels);
    } catch (const rulemonkey::Cancelled &) {
        throw TimeoutError(budget.limit_seconds(), budget.elapsed());
    }
}

void RuleMonkeySimulator::add_molecules(const std::string &molecule_type_name, int count) {
    impl_->sim->add_molecules(molecule_type_name, count);
}

int RuleMonkeySimulator::get_molecule_count(const std::string &molecule_type_name) const {
    return impl_->sim->get_molecule_count(molecule_type_name);
}

int RuleMonkeySimulator::get_species_count(const std::string &pattern) const {
    return impl_->sim->get_species_count(pattern);
}

void RuleMonkeySimulator::add_species(const std::string &pattern, int count) {
    impl_->sim->add_species(pattern, count);
}

void RuleMonkeySimulator::remove_species(const std::string &pattern, int count) {
    impl_->sim->remove_species(pattern, count);
}

void RuleMonkeySimulator::set_species_count(const std::string &pattern, int count) {
    impl_->sim->set_species_count(pattern, count);
}

void RuleMonkeySimulator::save_species(const std::string &path) const {
    impl_->sim->write_species_file(path);
}

double
RuleMonkeySimulator::evaluate_expression(const std::string &expr,
                                         const std::unordered_map<std::string, double> &extra) {
    return impl_->sim->evaluate_expression(
        bng2::respell(expr, bng2::NotAs::kEqualsZero, bng2::NegativeBase::kTyped), extra);
}

std::vector<std::string> RuleMonkeySimulator::get_observable_names() const {
    return impl_->sim->observable_names();
}

std::vector<double> RuleMonkeySimulator::get_observable_values() {
    return impl_->sim->get_observable_values();
}

double RuleMonkeySimulator::get_parameter(const std::string &name) const {
    return impl_->sim->get_parameter(name);
}

bool RuleMonkeySimulator::has_session() const { return impl_->sim->has_session(); }

double RuleMonkeySimulator::current_time() const { return impl_->sim->current_time(); }

void RuleMonkeySimulator::destroy_session() { impl_->sim->destroy_session(); }

void RuleMonkeySimulator::save_state(const std::string &path) const {
    impl_->sim->save_state(path);
}

void RuleMonkeySimulator::load_state(const std::string &path) { impl_->sim->load_state(path); }

void RuleMonkeySimulator::set_param(const std::string &name, double value) {
    // Upstream owns the whole cascade since RuleMonkey v3.7.0: the override
    // re-derives from `<Parameter expr=>`, so it reaches derived parameters,
    // the rate constants they feed, and — through any `<Species
    // concentration=>` expression naming them — the seed-species amounts a
    // scan point starts from (GH #44, richardposner/RuleMonkey#23). It also
    // validates the name and enforces "no override while a session is active",
    // so a throw here leaves the seed pins untouched.
    impl_->sim->set_param(name, value);
    // Seed amounts may have just moved; re-derive the half-up pins over them.
    impl_->apply_seed_rounding();
}

void RuleMonkeySimulator::set_params(const std::unordered_map<std::string, double> &values) {
    // One at a time, a point can pass through a NaN on the way, as d =
    // sqrt(b - a) does when a moves before b, and RuleMonkey refuses a
    // parameter that evaluates to NaN (richardposner/RuleMonkey#159).
    std::vector<std::pair<std::string, double>> const list(values.begin(), values.end());
    impl_->sim->set_params(list);
    impl_->apply_seed_rounding();
}

void RuleMonkeySimulator::clear_param_overrides() {
    impl_->sim->clear_param_overrides();
    impl_->apply_seed_rounding();
}

std::vector<RoundedSeedAmount> RuleMonkeySimulator::rounded_seed_amounts() const {
    return impl_->rounded_seeds;
}

std::vector<std::pair<std::string, double>> RuleMonkeySimulator::seed_amounts() const {
    std::vector<std::pair<std::string, double>> out;
    for (const auto &row : impl_->sim->initial_species()) {
        out.emplace_back(row.id, row.amount);
    }
    return out;
}

void RuleMonkeySimulator::set_species_amounts(
    const std::unordered_map<std::string, double> &amounts) {
    // Restore the pins as they were if the engine refuses one, so a refused
    // call leaves the next run seeded as before it.
    auto previous = std::move(impl_->species_amounts);
    impl_->species_amounts = amounts;
    try {
        impl_->apply_seed_rounding();
    } catch (...) {
        impl_->species_amounts = std::move(previous);
        impl_->apply_seed_rounding();
        throw;
    }
}

void RuleMonkeySimulator::set_reads_clock(bool enabled) { impl_->reads_clock = enabled; }

void RuleMonkeySimulator::set_molecule_limit(int limit) { impl_->sim->set_molecule_limit(limit); }

void RuleMonkeySimulator::set_block_same_complex_binding(bool enabled) {
    impl_->sim->set_block_same_complex_binding(enabled);
}

std::vector<std::string> RuleMonkeySimulator::unsupported_warnings() const {
    std::vector<std::string> warnings;
    for (const auto &feature : impl_->sim->unsupported_features()) {
        if (feature.severity == rulemonkey::Severity::Warn) {
            warnings.push_back(feature.element + ": " + feature.feature);
        }
    }
    return warnings;
}

const std::string &RuleMonkeySimulator::xml_path() const { return impl_->xml_path; }

} // namespace bngsim
