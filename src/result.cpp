// bngsim/src/result.cpp — Simulation result container implementation

#include "bngsim/result.hpp"

#include "bngsim/function_columns.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace bngsim {

Result::Result() = default;
Result::~Result() = default;
Result::Result(const Result &) = default;
Result &Result::operator=(const Result &) = default;
Result::Result(Result &&) noexcept = default;
Result &Result::operator=(Result &&) noexcept = default;

namespace {

// The number of values in a row-major block of `n_times` rows of `a` x `b`
// values, computed in size_t (issue #1524). The block sizes and the row offsets
// below used to be int products, which wrap past 2^31 values: 65537 output
// times x 65536 species came to 65536, a one-row buffer that each record()
// then wrote past the end of, and 49152 times wrapped negative and failed as
// "vector". In size_t both are the 25-34 GB requests they are, which allocate
// or fail as std::bad_alloc (MemoryError in Python). A request too large for
// any vector to hold, or a negative count, is refused here by name instead.
size_t block_values(const char *where, int n_times, int a, int b = 1) {
    const std::string shape = std::to_string(n_times) + " output times x " + std::to_string(a) +
                              (b == 1 ? std::string() : " x " + std::to_string(b)) + " values";
    if (n_times < 0 || a < 0 || b < 0) {
        throw std::invalid_argument(std::string(where) + ": negative size, " + shape);
    }
    const size_t limit = std::vector<double>().max_size();
    size_t n = static_cast<size_t>(n_times);
    for (int f : {a, b}) {
        const size_t factor = static_cast<size_t>(f);
        if (factor != 0 && n > limit / factor) {
            throw std::length_error(std::string(where) + ": " + shape +
                                    " is more than one buffer can hold");
        }
        n *= factor;
    }
    return n;
}

} // namespace

void Result::allocate(int n_times, int n_species, int n_observables) {
    const size_t n_species_values = block_values("Result::allocate", n_times, n_species);
    const size_t n_observable_values = block_values("Result::allocate", n_times, n_observables);

    n_times_ = n_times;
    n_species_ = n_species;
    n_observables_ = n_observables;

    time_.resize(static_cast<size_t>(n_times), 0.0);
    species_.resize(n_species_values, 0.0);
    observables_.resize(n_observable_values, 0.0);
}

void Result::set_time(int time_index, double t) {
    if (time_index < 0 || time_index >= n_times_) {
        throw std::out_of_range("time_index out of range in Result::set_time");
    }
    time_[time_index] = t;
}

void Result::record(int time_index, double t, const double *species_conc,
                    const double *observable_vals) {
    if (time_index < 0 || time_index >= n_times_) {
        throw std::out_of_range("time_index out of range in Result::record");
    }

    time_[time_index] = t;

    if (species_conc && n_species_ > 0) {
        std::memcpy(&species_[static_cast<size_t>(time_index) * n_species_], species_conc,
                    n_species_ * sizeof(double));
    }
    if (observable_vals && n_observables_ > 0) {
        std::memcpy(&observables_[static_cast<size_t>(time_index) * n_observables_],
                    observable_vals, n_observables_ * sizeof(double));
    }
}

void Result::record_expressions(int time_index, const double *expr_vals) {
    if (time_index < 0 || time_index >= n_times_ || n_expressions_ == 0)
        return;
    if (expr_vals) {
        std::memcpy(&expressions_[static_cast<size_t>(time_index) * n_expressions_], expr_vals,
                    n_expressions_ * sizeof(double));
    }
}

int Result::n_times() const { return n_times_; }
int Result::n_species() const { return n_species_; }
int Result::n_observables() const { return n_observables_; }

const std::vector<double> &Result::time() const { return time_; }
const std::vector<double> &Result::species_data() const { return species_; }
const std::vector<double> &Result::observable_data() const { return observables_; }
const std::vector<double> &Result::expression_data() const { return expressions_; }
int Result::n_expressions() const { return n_expressions_; }

void Result::set_species_names(const std::vector<std::string> &names) { species_names_ = names; }
void Result::set_observable_names(const std::vector<std::string> &names) {
    observable_names_ = names;
}
void Result::set_expression_names(const std::vector<std::string> &names) {
    expression_names_ = names;
    n_expressions_ = static_cast<int>(names.size());
    if (n_times_ > 0 && n_expressions_ > 0) {
        expressions_.resize(block_values("Result::set_expression_names", n_times_, n_expressions_),
                            0.0);
    }
}
const std::vector<std::string> &Result::species_names() const { return species_names_; }
const std::vector<std::string> &Result::observable_names() const { return observable_names_; }
const std::vector<std::string> &Result::expression_names() const { return expression_names_; }

void Result::set_reported_species_indices(std::vector<std::size_t> indices) {
    reported_species_indices_ = std::move(indices);
}
const std::vector<std::size_t> &Result::reported_species_indices() const {
    return reported_species_indices_;
}

SolverStats &Result::solver_stats() { return stats_; }
const SolverStats &Result::solver_stats() const { return stats_; }

SsaDiagnostics &Result::ssa_diagnostics() { return ssa_diag_; }
const SsaDiagnostics &Result::ssa_diagnostics() const { return ssa_diag_; }

// ─── Sensitivity data ────────────────────────────────────────────────────────

void Result::allocate_sensitivities(int n_times, int n_species, int n_params) {
    const size_t n_values =
        block_values("Result::allocate_sensitivities", n_times, n_species, n_params);
    n_sens_params_ = n_params;
    sensitivities_.resize(n_values, 0.0);
}

void Result::record_sensitivities(int time_index, const double *const *sens_data, int n_species,
                                  int n_params) {
    if (time_index < 0 || time_index >= n_times_ || n_sens_params_ == 0)
        return;
    // sens_data[p][i] = dY_i/dp_p at this time point
    // We store as [time][species][param] = sensitivities_[t*ns*np + i*np + p]
    const size_t offset = static_cast<size_t>(time_index) * n_species * n_params;
    for (int p = 0; p < n_params; ++p) {
        for (int i = 0; i < n_species; ++i) {
            sensitivities_[offset + static_cast<size_t>(i) * n_params + p] = sens_data[p][i];
        }
    }
}

void Result::set_sens_param_names(const std::vector<std::string> &names) {
    sens_param_names_ = names;
}

const std::vector<double> &Result::sensitivity_data() const {
    refuse_taken(SensitivityBlock::Species);
    return sensitivities_;
}
int Result::n_sens_params() const { return n_sens_params_; }
const std::vector<std::string> &Result::sens_param_names() const { return sens_param_names_; }

void Result::add_one_sided_switch(OneSidedSwitch entry) {
    one_sided_switches_.push_back(std::move(entry));
}

void Result::move_one_sided_switches(const std::function<double(double)> &moved) {
    for (OneSidedSwitch &entry : one_sided_switches_)
        entry.t = moved(entry.t);
}

const std::vector<Result::OneSidedSwitch> &Result::one_sided_switches() const {
    return one_sided_switches_;
}

// ─── IC sensitivity data ─────────────────────────────────────────────────────

void Result::allocate_sensitivities_ic(int n_times, int n_species, int n_ic) {
    const size_t n_values =
        block_values("Result::allocate_sensitivities_ic", n_times, n_species, n_ic);
    n_sens_ic_species_ = n_ic;
    sensitivities_ic_.resize(n_values, 0.0);
}

void Result::record_sensitivities_ic(int time_index, const double *const *sens_data, int n_species,
                                     int n_ic) {
    if (time_index < 0 || time_index >= n_times_ || n_sens_ic_species_ == 0)
        return;
    const size_t offset = static_cast<size_t>(time_index) * n_species * n_ic;
    for (int p = 0; p < n_ic; ++p) {
        for (int i = 0; i < n_species; ++i) {
            sensitivities_ic_[offset + static_cast<size_t>(i) * n_ic + p] = sens_data[p][i];
        }
    }
}

void Result::set_sens_ic_species_names(const std::vector<std::string> &names) {
    sens_ic_species_names_ = names;
}

const std::vector<double> &Result::sensitivity_ic_data() const {
    refuse_taken(SensitivityBlock::SpeciesIc);
    return sensitivities_ic_;
}
int Result::n_sens_ic_species() const { return n_sens_ic_species_; }
const std::vector<std::string> &Result::sens_ic_species_names() const {
    return sens_ic_species_names_;
}

// ─── Observable / expression output sensitivities (GH #196) ──────────────────
//
// Storage only — these mirror the species blocks above. record_* is a no-op
// until allocate_* has sized the buffer (the empty-buffer guard), so a stray
// record on an unpopulated block can never index out of range.

void Result::allocate_observable_sensitivities(int n_times, int n_observables, int n_params) {
    observable_sensitivities_.assign(
        block_values("Result::allocate_observable_sensitivities", n_times, n_observables, n_params),
        0.0);
}

void Result::record_observable_sensitivities(int time_index, const double *const *sens_data,
                                             int n_observables, int n_params) {
    if (time_index < 0 || time_index >= n_times_ || observable_sensitivities_.empty())
        return;
    size_t offset = static_cast<size_t>(time_index) * n_observables * n_params;
    for (int p = 0; p < n_params; ++p) {
        for (int i = 0; i < n_observables; ++i) {
            observable_sensitivities_[offset + static_cast<size_t>(i) * n_params + p] =
                sens_data[p][i];
        }
    }
}

const std::vector<double> &Result::observable_sensitivity_data() const {
    refuse_taken(SensitivityBlock::Observable);
    return observable_sensitivities_;
}

void Result::allocate_expression_sensitivities(int n_times, int n_expressions, int n_params) {
    expression_sensitivities_.assign(
        block_values("Result::allocate_expression_sensitivities", n_times, n_expressions, n_params),
        0.0);
}

void Result::record_expression_sensitivities(int time_index, const double *const *sens_data,
                                             int n_expressions, int n_params) {
    if (time_index < 0 || time_index >= n_times_ || expression_sensitivities_.empty())
        return;
    size_t offset = static_cast<size_t>(time_index) * n_expressions * n_params;
    for (int p = 0; p < n_params; ++p) {
        for (int i = 0; i < n_expressions; ++i) {
            expression_sensitivities_[offset + static_cast<size_t>(i) * n_params + p] =
                sens_data[p][i];
        }
    }
}

const std::vector<double> &Result::expression_sensitivity_data() const {
    refuse_taken(SensitivityBlock::Expression);
    return expression_sensitivities_;
}

void Result::allocate_observable_sensitivities_ic(int n_times, int n_observables, int n_ic) {
    observable_sensitivities_ic_.assign(
        block_values("Result::allocate_observable_sensitivities_ic", n_times, n_observables, n_ic),
        0.0);
}

void Result::record_observable_sensitivities_ic(int time_index, const double *const *sens_data,
                                                int n_observables, int n_ic) {
    if (time_index < 0 || time_index >= n_times_ || observable_sensitivities_ic_.empty())
        return;
    size_t offset = static_cast<size_t>(time_index) * n_observables * n_ic;
    for (int k = 0; k < n_ic; ++k) {
        for (int i = 0; i < n_observables; ++i) {
            observable_sensitivities_ic_[offset + static_cast<size_t>(i) * n_ic + k] =
                sens_data[k][i];
        }
    }
}

const std::vector<double> &Result::observable_sensitivity_ic_data() const {
    refuse_taken(SensitivityBlock::ObservableIc);
    return observable_sensitivities_ic_;
}

void Result::allocate_expression_sensitivities_ic(int n_times, int n_expressions, int n_ic) {
    expression_sensitivities_ic_.assign(
        block_values("Result::allocate_expression_sensitivities_ic", n_times, n_expressions, n_ic),
        0.0);
}

void Result::record_expression_sensitivities_ic(int time_index, const double *const *sens_data,
                                                int n_expressions, int n_ic) {
    if (time_index < 0 || time_index >= n_times_ || expression_sensitivities_ic_.empty())
        return;
    size_t offset = static_cast<size_t>(time_index) * n_expressions * n_ic;
    for (int k = 0; k < n_ic; ++k) {
        for (int i = 0; i < n_expressions; ++i) {
            expression_sensitivities_ic_[offset + static_cast<size_t>(i) * n_ic + k] =
                sens_data[k][i];
        }
    }
}

const std::vector<double> &Result::expression_sensitivity_ic_data() const {
    refuse_taken(SensitivityBlock::ExpressionIc);
    return expression_sensitivities_ic_;
}

// ─── Handing a sensitivity block over (issue #2553) ──────────────────────────

void Result::refuse_taken(SensitivityBlock which) const {
    if (taken_ & (1u << static_cast<unsigned>(which))) {
        throw std::logic_error("This run's sensitivities were handed to its bngsim.Result, which "
                               "holds the only copy; read them there");
    }
}

void Result::refuse_any_taken(const char *what) const {
    if (taken_ != 0) {
        throw std::logic_error(std::string(what) +
                               ": this run's sensitivities were handed to its bngsim.Result, and "
                               "its rows can no longer change");
    }
}

std::vector<double> Result::take_sensitivities(SensitivityBlock which,
                                               const std::vector<size_t> &keep) {
    refuse_taken(which);
    std::vector<double> *block = nullptr;
    int depth = 0;
    switch (which) {
    case SensitivityBlock::Species:
        block = &sensitivities_;
        depth = n_sens_params_;
        break;
    case SensitivityBlock::SpeciesIc:
        block = &sensitivities_ic_;
        depth = n_sens_ic_species_;
        break;
    case SensitivityBlock::Observable:
        block = &observable_sensitivities_;
        depth = n_sens_params_;
        break;
    case SensitivityBlock::ObservableIc:
        block = &observable_sensitivities_ic_;
        depth = n_sens_ic_species_;
        break;
    case SensitivityBlock::Expression:
        block = &expression_sensitivities_;
        depth = n_sens_params_;
        break;
    case SensitivityBlock::ExpressionIc:
        block = &expression_sensitivities_ic_;
        depth = n_sens_ic_species_;
        break;
    }
    if (block == nullptr || block->empty() || n_times_ <= 0 || depth <= 0) {
        return {};
    }
    const auto row = static_cast<size_t>(depth);
    const auto n_t = static_cast<size_t>(n_times_);
    const size_t n_rows = block->size() / (n_t * row);
    for (size_t i = 0; i < keep.size(); ++i) {
        if (keep[i] >= n_rows || (i > 0 && keep[i] <= keep[i - 1])) {
            throw std::out_of_range("Result::take_sensitivities: row " + std::to_string(keep[i]) +
                                    " of " + std::to_string(n_rows) +
                                    " is out of range or out of order");
        }
    }
    const size_t n_kept = n_t * keep.size() * row;
    std::vector<double> out;
    if (keep.size() == n_rows) {
        out = std::move(*block);
    } else if (keep.size() * 2 <= n_rows) {
        // Few rows kept: a block of their own, and the large one freed.
        out.resize(n_kept);
        double *dst = out.data();
        for (size_t t = 0; t < n_t; ++t) {
            for (size_t k : keep) {
                const double *src = block->data() + (t * n_rows + k) * row;
                dst = std::copy(src, src + row, dst);
            }
        }
    } else {
        // Most rows kept: moved up within the block. Each goes to its own place
        // or an earlier one, and the rows after it are not yet written.
        double *dst = block->data();
        for (size_t t = 0; t < n_t; ++t) {
            for (size_t k : keep) {
                const double *src = block->data() + (t * n_rows + k) * row;
                if (src != dst) {
                    std::copy(src, src + row, dst);
                }
                dst += row;
            }
        }
        block->resize(n_kept);
        out = std::move(*block);
    }
    std::vector<double>().swap(*block);
    taken_ |= 1u << static_cast<unsigned>(which);
    return out;
}

void Result::drop_outputs() {
    n_observables_ = 0;
    n_expressions_ = 0;
    for (auto *block :
         {&observables_, &expressions_, &observable_sensitivities_, &expression_sensitivities_,
          &observable_sensitivities_ic_, &expression_sensitivities_ic_}) {
        block->clear();
        block->shrink_to_fit();
    }
    observable_names_.clear();
    expression_names_.clear();
    // Handed over or not, this result has none of them now (issue #2553).
    for (auto which : {SensitivityBlock::Observable, SensitivityBlock::ObservableIc,
                       SensitivityBlock::Expression, SensitivityBlock::ExpressionIc}) {
        taken_ &= ~(1u << static_cast<unsigned>(which));
    }
}

// ─── Truncate (steady-state early-stop) ──────────────────────────────────────

void Result::truncate(int new_n_times) {
    if (new_n_times < 0 || new_n_times > n_times_) {
        throw std::out_of_range("Result::truncate: new_n_times (" + std::to_string(new_n_times) +
                                ") out of range [0, " + std::to_string(n_times_) + "]");
    }
    if (new_n_times == n_times_) {
        return;
    }
    refuse_any_taken("Result::truncate");

    time_.resize(new_n_times);
    if (n_species_ > 0) {
        species_.resize(static_cast<size_t>(new_n_times) * n_species_);
    }
    if (n_observables_ > 0) {
        observables_.resize(static_cast<size_t>(new_n_times) * n_observables_);
    }
    if (n_expressions_ > 0) {
        expressions_.resize(static_cast<size_t>(new_n_times) * n_expressions_);
    }
    if (n_sens_params_ > 0) {
        sensitivities_.resize(static_cast<size_t>(new_n_times) * n_species_ * n_sens_params_);
    }
    if (n_sens_ic_species_ > 0) {
        sensitivities_ic_.resize(static_cast<size_t>(new_n_times) * n_species_ *
                                 n_sens_ic_species_);
    }

    // GH #196 output sensitivities: row/depth counts aren't tracked here, so
    // shrink each block by its per-time-point stride (size / old n_times_).
    // n_times_ > 0 is guaranteed (new_n_times == n_times_ returned above).
    auto shrink = [&](std::vector<double> &block) {
        if (!block.empty()) {
            size_t per_time = block.size() / static_cast<size_t>(n_times_);
            block.resize(static_cast<size_t>(new_n_times) * per_time);
        }
    };
    shrink(observable_sensitivities_);
    shrink(expression_sensitivities_);
    shrink(observable_sensitivities_ic_);
    shrink(expression_sensitivities_ic_);
    if (n_reaction_stats_ > 0) { // GH #616
        reaction_counts_.resize(static_cast<size_t>(new_n_times) * n_reaction_stats_);
        reaction_integrals_.resize(static_cast<size_t>(new_n_times) * n_reaction_stats_);
    }

    n_times_ = new_n_times;
}

void Result::keep_rows(int begin, int end) {
    if (begin < 0 || end < begin || end > n_times_) {
        throw std::out_of_range("Result::keep_rows: [" + std::to_string(begin) + ", " +
                                std::to_string(end) + ") is not within [0, " +
                                std::to_string(n_times_) + "]");
    }
    if (begin > 0) {
        refuse_any_taken("Result::keep_rows");
        // Every per-time buffer is row-major with time leading, so the first
        // `begin` rows are its first begin * (size / n_times_) values. A block
        // the run did not record is empty and stays so.
        const auto n_old = static_cast<size_t>(n_times_);
        auto erase_front = [&](std::vector<double> &block) {
            if (block.empty()) {
                return;
            }
            const size_t per_time = block.size() / n_old;
            block.erase(block.begin(),
                        block.begin() + static_cast<std::ptrdiff_t>(begin * per_time));
        };
        erase_front(time_);
        erase_front(species_);
        erase_front(observables_);
        erase_front(expressions_);
        erase_front(sensitivities_);
        erase_front(sensitivities_ic_);
        erase_front(observable_sensitivities_);
        erase_front(expression_sensitivities_);
        erase_front(observable_sensitivities_ic_);
        erase_front(expression_sensitivities_ic_);
        erase_front(reaction_counts_);
        erase_front(reaction_integrals_);
        n_times_ -= begin;
    }
    truncate(end - begin);
}

// ─── Rows between the grid's (issue #2352) ───────────────────────────────────

void Result::move_row_out(int k, double t, Result &rows) {
    if (k < 0 || k >= n_times_) {
        throw std::out_of_range("Result::move_row_out: row " + std::to_string(k) +
                                " is not within [0, " + std::to_string(n_times_) + ")");
    }
    if (rows.n_times_ >= std::numeric_limits<int>::max() - n_times_) {
        throw std::length_error("Result::move_row_out: " + std::to_string(rows.n_times_) +
                                " rows between the " + std::to_string(n_times_) +
                                " of the grid are as many as one result can hold");
    }
    // Every per-time buffer is row-major with time leading: row k is its
    // values [k * per_time, (k + 1) * per_time). One the run did not record is
    // empty and stays so.
    const auto n = static_cast<size_t>(n_times_);
    auto move_out = [&](std::vector<double> &mine, std::vector<double> &theirs) {
        if (mine.empty()) {
            return;
        }
        const size_t per_time = mine.size() / n;
        const auto first = mine.begin() + static_cast<std::ptrdiff_t>(k * per_time);
        const auto last = first + static_cast<std::ptrdiff_t>(per_time);
        theirs.insert(theirs.end(), first, last);
        std::fill(first, last, 0.0);
    };
    move_out(time_, rows.time_);
    move_out(species_, rows.species_);
    move_out(observables_, rows.observables_);
    move_out(expressions_, rows.expressions_);
    move_out(sensitivities_, rows.sensitivities_);
    move_out(sensitivities_ic_, rows.sensitivities_ic_);
    move_out(observable_sensitivities_, rows.observable_sensitivities_);
    move_out(expression_sensitivities_, rows.expression_sensitivities_);
    move_out(observable_sensitivities_ic_, rows.observable_sensitivities_ic_);
    move_out(expression_sensitivities_ic_, rows.expression_sensitivities_ic_);
    move_out(reaction_counts_, rows.reaction_counts_);
    move_out(reaction_integrals_, rows.reaction_integrals_);
    rows.time_.back() = t;
    ++rows.n_times_;
}

void Result::merge_rows(Result &&rows, const std::vector<int> &before) {
    const int n_added = rows.n_times_;
    if (before.size() != static_cast<size_t>(n_added)) {
        throw std::invalid_argument("Result::merge_rows: " + std::to_string(before.size()) +
                                    " places for " + std::to_string(n_added) + " rows");
    }
    if (n_added == 0) {
        return;
    }
    if (n_times_ <= 0 || n_added > std::numeric_limits<int>::max() - n_times_) {
        throw std::length_error("Result::merge_rows: " + std::to_string(n_added) +
                                " rows cannot go among " + std::to_string(n_times_));
    }
    const auto n_old = static_cast<size_t>(n_times_);
    const auto n_new = n_old + static_cast<size_t>(n_added);
    // One buffer at a time, and the added rows' buffer freed once it is
    // merged: the most held at once is the result and one buffer over.
    auto merge = [&](std::vector<double> &mine, std::vector<double> &theirs) {
        if (mine.empty()) {
            return;
        }
        const size_t per_time = mine.size() / n_old;
        std::vector<double> out;
        out.reserve(n_new * per_time);
        size_t i = 0; // the next added row
        const auto add = [&](const std::vector<double> &from, size_t row) {
            const auto first = from.begin() + static_cast<std::ptrdiff_t>(row * per_time);
            out.insert(out.end(), first, first + static_cast<std::ptrdiff_t>(per_time));
        };
        for (size_t k = 0; k < n_old; ++k) {
            for (; i < static_cast<size_t>(n_added) && before[i] <= static_cast<int>(k); ++i)
                add(theirs, i);
            add(mine, k);
        }
        for (; i < static_cast<size_t>(n_added); ++i)
            add(theirs, i);
        mine.swap(out);
        std::vector<double>().swap(theirs);
    };
    merge(time_, rows.time_);
    merge(species_, rows.species_);
    merge(observables_, rows.observables_);
    merge(expressions_, rows.expressions_);
    merge(sensitivities_, rows.sensitivities_);
    merge(sensitivities_ic_, rows.sensitivities_ic_);
    merge(observable_sensitivities_, rows.observable_sensitivities_);
    merge(expression_sensitivities_, rows.expression_sensitivities_);
    merge(observable_sensitivities_ic_, rows.observable_sensitivities_ic_);
    merge(expression_sensitivities_ic_, rows.expression_sensitivities_ic_);
    merge(reaction_counts_, rows.reaction_counts_);
    merge(reaction_integrals_, rows.reaction_integrals_);
    rows.n_times_ = 0;
    n_times_ = static_cast<int>(n_new);
}

// ─── SSA per-reaction event statistics (GH #616) ─────────────────────────────

void Result::allocate_reaction_stats(int n_times, int n_reactions) {
    const size_t n_values = block_values("Result::allocate_reaction_stats", n_times, n_reactions);
    n_reaction_stats_ = n_reactions;
    reaction_counts_.assign(n_values, 0.0);
    reaction_integrals_.assign(n_values, 0.0);
}

void Result::record_reaction_stats(int time_index, const double *counts, const double *integrals) {
    if (time_index < 0 || time_index >= n_times_ || n_reaction_stats_ == 0)
        return;
    const size_t offset = static_cast<size_t>(time_index) * n_reaction_stats_;
    std::copy(counts, counts + n_reaction_stats_, reaction_counts_.begin() + offset);
    std::copy(integrals, integrals + n_reaction_stats_, reaction_integrals_.begin() + offset);
}

void Result::set_reaction_labels(const std::vector<std::string> &labels) {
    reaction_labels_ = labels;
}
int Result::n_reaction_stats() const { return n_reaction_stats_; }
const std::vector<double> &Result::reaction_firing_counts() const { return reaction_counts_; }
const std::vector<double> &Result::reaction_propensity_integrals() const {
    return reaction_integrals_;
}
const std::vector<std::string> &Result::reaction_labels() const { return reaction_labels_; }

// ─── Export helpers ──────────────────────────────────────────────────────────

void Result::to_gdat(const std::string &path, bool print_functions, bool print_rate_laws) const {
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open file for writing: " + path);
    }

    out << std::setprecision(12) << std::scientific;

    // Optional function (expression) columns, in declared order: user-named
    // functions when print_functions, plus the auto-generated _rateLawN columns
    // when print_rate_laws. Headers are always bare (no "()"), so the output is
    // byte-identical across every simulation method.
    const std::vector<size_t> func_cols =
        gdat_function_indices(expression_names_, print_functions, print_rate_laws);

    // User-facing observable columns, dropping the loader's internal
    // network-rewrite scaffolding observables (issue #61). run_network never
    // emits these, so including them would break .gdat column-set parity.
    const std::vector<size_t> obs_cols = public_observable_indices(observable_names_);

    // Header line
    out << "#          time";
    for (size_t c : obs_cols) {
        out << "          " << observable_names_[c];
    }
    for (size_t c : func_cols) {
        out << "          " << expression_names_[c];
    }
    out << "\n";

    // Data lines
    for (int t = 0; t < n_times_; ++t) {
        out << " " << std::setw(18) << time_[t];
        for (size_t c : obs_cols) {
            out << " " << std::setw(18)
                << observables_[static_cast<size_t>(t) * n_observables_ + c];
        }
        for (size_t c : func_cols) {
            out << " " << std::setw(18)
                << expressions_[static_cast<size_t>(t) * n_expressions_ + c];
        }
        out << "\n";
    }
}

void write_cdat(const std::string &path, const double *time, std::size_t n_times,
                const double *species, std::size_t n_species,
                const std::vector<std::string> &species_names,
                const std::vector<std::size_t> &cols) {
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open file for writing: " + path);
    }

    out << std::setprecision(12) << std::scientific;

    // Header line
    out << "#          time";
    for (std::size_t j : cols) {
        out << "          " << species_names[j];
    }
    out << "\n";

    // Data lines
    for (std::size_t t = 0; t < n_times; ++t) {
        out << " " << std::setw(18) << time[t];
        for (std::size_t j : cols) {
            out << " " << std::setw(18) << species[t * n_species + j];
        }
        out << "\n";
    }
}

void Result::to_cdat(const std::string &path) const {
    // GH #71: project to the reported species subset. Empty ⇒ all species
    // (every existing model — byte-identical column set and ordering).
    std::vector<std::size_t> cols = reported_species_indices_;
    if (cols.empty()) {
        cols.reserve(n_species_);
        for (int j = 0; j < n_species_; ++j) {
            cols.push_back(static_cast<std::size_t>(j));
        }
    }
    write_cdat(path, time_.data(), static_cast<std::size_t>(n_times_), species_.data(),
               static_cast<std::size_t>(n_species_), species_names_, cols);
}

// ─── Non-finite forward sensitivities (issue #384) ───────────────────────────
// Rationale in result.hpp.

namespace {

// One output point's non-finite census. inf and nan are counted apart because
// they mean different things and want different advice (issue #394): an inf is
// a derivative that genuinely diverges — the model sitting on a branch point of
// its own — while a nan is an arithmetic accident over a derivative that exists.
struct PointCensus {
    std::set<int> cols;
    size_t n_inf = 0;
    size_t n_nan = 0;

    size_t total() const { return n_inf + n_nan; }
    bool empty() const { return cols.empty(); }
};

PointCensus census_at(const std::vector<double> &data, int ti, int n_species, int n_cols) {
    PointCensus c;
    const size_t stride = static_cast<size_t>(n_species) * static_cast<size_t>(n_cols);
    for (int si = 0; si < n_species; ++si) {
        for (int ci = 0; ci < n_cols; ++ci) {
            const size_t k = static_cast<size_t>(ti) * stride +
                             static_cast<size_t>(si) * static_cast<size_t>(n_cols) +
                             static_cast<size_t>(ci);
            if (k < data.size() && !std::isfinite(data[k])) {
                c.cols.insert(ci);
                if (std::isinf(data[k])) {
                    ++c.n_inf;
                } else {
                    ++c.n_nan;
                }
            }
        }
    }
    return c;
}

// "'k_on', 'k_off'", summarized past six — a budget-capped parameter list runs
// to hundreds of columns, and a message that names all of them is one no
// terminal will show.
std::string name_columns(const std::set<int> &cols, const std::vector<std::string> &col_names) {
    std::ostringstream os;
    bool first = true;
    int shown = 0;
    for (int ci : cols) {
        if (shown++ == 6) {
            os << ", … (" << (cols.size() - 6) << " more)";
            break;
        }
        os << (first ? "'" : ", '")
           << (ci < static_cast<int>(col_names.size()) ? col_names[ci] : std::to_string(ci)) << "'";
        first = false;
    }
    return os.str();
}

// "10 nan cell(s)" / "10 inf cell(s)" / "10 cell(s) (4 inf, 6 nan)". A
// homogeneous point is the common case and reads better without the breakdown;
// a mixed one needs it, because the two halves point at different causes.
std::string census_phrase(const PointCensus &c) {
    std::ostringstream os;
    if (c.n_inf == 0) {
        os << c.n_nan << " nan cell(s)";
    } else if (c.n_nan == 0) {
        os << c.n_inf << " inf cell(s)";
    } else {
        os << c.total() << " cell(s) (" << c.n_inf << " inf, " << c.n_nan << " nan)";
    }
    return os.str();
}

double time_at(const std::vector<double> &times, int ti) {
    return ti < static_cast<int>(times.size()) ? times[ti] : 0.0;
}

} // namespace

void refuse_nonfinite_sensitivity_block(const std::vector<double> &data,
                                        const std::vector<double> &times, int n_times,
                                        int n_species, int n_cols,
                                        const std::vector<std::string> &col_names,
                                        const std::string &axis) {
    if (n_cols <= 0 || n_species <= 0 || data.empty()) {
        return;
    }
    // Report the FIRST bad output point and every column implicated there: the
    // time localizes the event for a bisection, and the column names what to
    // drop to get a usable run out of the same model.
    //
    // The scan runs on past that point when it found no inf there, because
    // "somewhere later a derivative diverges" changes the reading of the whole
    // failure (issue #394) — and it stops at the first inf it finds. That costs
    // a second pass over the tensor only on a run that is already failing.
    int bad_ti = -1;
    int inf_ti = -1;
    PointCensus bad;
    PointCensus first_inf;
    for (int ti = 0; ti < n_times; ++ti) {
        const PointCensus c = census_at(data, ti, n_species, n_cols);
        if (c.empty()) {
            continue;
        }
        if (bad_ti < 0) {
            bad_ti = ti;
            bad = c;
        }
        if (c.n_inf > 0) {
            inf_ti = ti;
            first_inf = c;
            break;
        }
    }
    if (bad_ti < 0) {
        return;
    }

    std::ostringstream os;
    os << "Forward sensitivity returned a non-finite value: " << census_phrase(bad)
       << " at the first affected output point t=" << time_at(times, bad_ti) << " (index " << bad_ti
       << " of " << n_times << "), in " << axis << " " << name_columns(bad.cols, col_names) << ".";

    if (inf_ti > bad_ti) {
        os << " The first inf cell is later, at t=" << time_at(times, inf_ti) << " (index "
           << inf_ti << "), in " << axis << " " << name_columns(first_inf.cols, col_names) << ".";
    }
    if (inf_ti >= 0) {
        os << " An inf is a derivative that diverges rather than an arithmetic accident: the "
              "model is usually sitting on a branch point of its own — a square root or a "
              "fractional power at zero, often at a parameter's shipped value — and there is no "
              "finite number to return. Move that parameter off the singular value, or take "
              "output points that avoid it.";
    }
    if (bad.n_nan > 0) {
        // Do NOT read a nan as "therefore a bngsim defect". Both models issue
        // #394 identified as having no defect at all — a genuinely unbounded
        // derivative — would reach this scan as nan, not as inf: the inf is
        // annihilated somewhere between where it is born and the output. (GH
        // #395 now intercepts those two in the sensitivity RHS, so they no
        // longer arrive here; it moved where the value is caught, not the
        // arithmetic, and this scan is still the backstop for every column
        // CVODES difference-quotients itself.) So the census tells a reader
        // which arithmetic arrived, and the parameter's own value is what tells
        // them which of the two causes it was.
        os << " A nan is an arithmetic accident — 0*inf, inf/inf, 0/0 or a domain error. Usually "
              "the derivative exists and the emitted form lost it, which has been a bngsim defect "
              "every time so far. But a derivative that "
              "genuinely diverges also arrives as nan once its inf is annihilated, so before "
              "reading this as a defect check whether the named column's parameter sits at a "
              "singular value of its own — a square root or a fractional power at zero.";
    }
    os << " The state trajectory and the solver's own counters can both be clean when this "
          "happens — CVODES' error test cannot reject a value that is already NaN, because "
          "every comparison against NaN is false, and an inf reaches the output the same way. "
          "Check n_sens_err_test_fails in Result.solver_stats for what the sensitivity solve "
          "actually rejected.";
    if (bad.n_nan > 0) {
        // The floor is ONE cause, not the cause: issue #388 measured 14 corpus
        // models that stay non-finite with it switched off, so promising it as
        // the remedy would send those callers down a dead end. Offered only for
        // a nan — neither knob moves a derivative that is unbounded (GH #394).
        os << " A tighter atol often resolves it, and BNGSIM_SENS_ERROR_FLOOR=0 disables the "
              "sensitivity tolerance floor, whose relaxation admits the blow-up on some models — "
              "though not on the ones that fail at the first output point, whose derivative was "
              "never defined.";
    }
    throw std::runtime_error(os.str());
}

void refuse_nonfinite_sensitivities(const Result &result) {
    const int n_p = result.n_sens_params();
    const int n_ic = result.n_sens_ic_species();
    if (n_p <= 0 && n_ic <= 0) {
        return;
    }
    const int n_t = result.n_times();
    const int ns = result.n_species();
    refuse_nonfinite_sensitivity_block(result.sensitivity_data(), result.time(), n_t, ns, n_p,
                                       result.sens_param_names(), "parameter column");
    refuse_nonfinite_sensitivity_block(result.sensitivity_ic_data(), result.time(), n_t, ns, n_ic,
                                       result.sens_ic_species_names(), "initial-condition column");
}

} // namespace bngsim
