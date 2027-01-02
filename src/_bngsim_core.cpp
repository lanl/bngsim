// bngsim/src/_bngsim_core.cpp — pybind11 bindings for bngsim
//
// Wraps the C++ engine as a Python extension module `_bngsim_core`.
// The high-level Python API (Model, Simulator, Result) lives in python/bngsim/
// and delegates to these bindings.
//
// Exposes NumPy-friendly bindings, using zero-copy transfers where possible.
// GIL is released during simulation for parallel-friendly execution.

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <bngsim/bngsim.hpp>
#include <bngsim/c_locale_numbers.hpp>
#include <bngsim/cc_jit.hpp>
#include <bngsim/dynamic_library.hpp>
#include <bngsim/expr_compat.hpp>
#include <bngsim/expression.hpp>
#include <bngsim/function_columns.hpp>
#include <bngsim/mir_jit.hpp>
#include <bngsim/mir_jit_cache.hpp>
#include <bngsim/refusals.hpp>
#include <bngsim/sparse_jacobian.hpp>
#include <bngsim/steady_state.hpp>
#include <bngsim/wallclock.hpp>

#include "smooth_term.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint> // uintptr_t (_MirJit.address, issue #1575)
#include <cstring>
#include <ctime> // localtime_r, for _read_local_time (issue #2319)
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <type_traits>

namespace py = pybind11;

// ─── Helper: convert flat row-major vector to 2D NumPy array ─────────────────
//
// Zero-copy when possible: we move the data into a new vector owned by the
// capsule attached to the NumPy array. The original Result object can be freed.
static py::array_t<double> vec_to_ndarray_2d(const std::vector<double> &data, int n_rows,
                                             int n_cols) {
    if (data.empty() || n_rows == 0 || n_cols == 0) {
        return py::array_t<double>({n_rows, n_cols});
    }
    // Copy data into a heap-allocated vector that the capsule will own
    auto *vec = new std::vector<double>(data);
    auto capsule = py::capsule(vec, [](void *p) { delete static_cast<std::vector<double> *>(p); });
    return py::array_t<double>({n_rows, n_cols},         // shape
                               {n_cols * sizeof(double), // strides (row-major)
                                sizeof(double)},
                               vec->data(), // data pointer
                               capsule      // prevent deallocation
    );
}

// ─── Helper: the kept columns of a flat row-major matrix as a 2D NumPy array ──
//
// Issue #2163: each value is copied once, straight into the array's own buffer,
// and all of them in one memcpy when every column is kept. Gathering the kept
// columns into a std::vector first, one push_back at a time, and handing that to
// vec_to_ndarray_2d copied each value twice: observable_data took five times as
// long as species_data for an array of the same shape. ``keep`` ascends, as
// public_observable_indices and user_function_indices return it.
static py::array_t<double> kept_columns_to_ndarray_2d(const std::vector<double> &data, int n_rows,
                                                      int n_cols_raw,
                                                      const std::vector<size_t> &keep) {
    const auto n_cols = static_cast<py::ssize_t>(keep.size());
    py::array_t<double> out({static_cast<py::ssize_t>(n_rows), n_cols});
    if (n_rows == 0 || n_cols == 0) {
        return out;
    }
    double *dst = out.mutable_data();
    if (keep.size() == static_cast<size_t>(n_cols_raw) &&
        keep.back() == static_cast<size_t>(n_cols_raw) - 1) {
        std::memcpy(dst, data.data(), static_cast<size_t>(n_rows) * keep.size() * sizeof(double));
        return out;
    }
    for (int t = 0; t < n_rows; ++t) {
        const double *row = data.data() + static_cast<size_t>(t) * n_cols_raw;
        for (size_t c : keep) {
            *dst++ = row[c];
        }
    }
    return out;
}

// .gdat/.scan function-column convention: see bngsim/function_columns.hpp.
// bngsim's function enumerator collects all functions (including the internal
// _rateLawN entries), so the default Result expression columns are filtered at
// this boundary — downstream consumers use them as in-memory column keys. Names
// are always bare (no "()"); the _rateLawN columns are recoverable via the
// raw_expression_* accessors and selectable at write time with print_rate_laws.
using bngsim::is_auto_rate_law;
using bngsim::user_function_indices;

// ─── Helper: convert 1D vector to NumPy array ────────────────────────────────
static py::array_t<double> vec_to_ndarray_1d(const std::vector<double> &data) {
    if (data.empty()) {
        return py::array_t<double>(0);
    }
    auto *vec = new std::vector<double>(data);
    auto capsule = py::capsule(vec, [](void *p) { delete static_cast<std::vector<double> *>(p); });
    return py::array_t<double>({static_cast<py::ssize_t>(vec->size())}, {sizeof(double)},
                               vec->data(), capsule);
}

// ─── Helper: reshape a stored output-sensitivity buffer to a 3D NumPy array ───
// GH #196. The buffer is row-major [time][row][depth]; the row count is
// recovered from the buffer size (data.size() / (n_times * depth)) since the
// Result class does not track it separately. An empty/unpopulated buffer yields
// an empty (0,0,0) array, matching the species-sensitivity accessors.
//
// The middle (row) axis is projected to ``keep``. The expression
// output-sensitivity blocks (GH #198) are recorded with one row per *raw*
// function (including the auto-generated _rateLawN intermediates); this drops
// those rows so the returned block aligns with the filtered ``expression_names``
// a selector indexes into — exactly mirroring how ``expression_data`` filters
// the value columns.
//
// Issue #2210: each kept row is copied once, straight into the array's own
// buffer, and the whole block in one memcpy when every row is kept, as
// kept_columns_to_ndarray_2d does for the 2-D blocks (issue #2163). Gathered
// into a std::vector one push_back at a time, observable_sensitivity_data took
// twice as long as sensitivity_data for a block of the same shape.
static py::array_t<double> sens_block_to_ndarray_3d_rows(const std::vector<double> &data,
                                                         int n_times, int depth,
                                                         const std::vector<size_t> &keep) {
    if (data.empty() || n_times == 0 || depth == 0 || keep.empty()) {
        return py::array_t<double>({0, 0, 0});
    }
    const size_t row = static_cast<size_t>(depth);
    const size_t n_rows_raw = data.size() / (static_cast<size_t>(n_times) * row);
    py::array_t<double> out({static_cast<py::ssize_t>(n_times),
                             static_cast<py::ssize_t>(keep.size()),
                             static_cast<py::ssize_t>(depth)});
    double *dst = out.mutable_data();
    bool every_row = keep.size() == n_rows_raw;
    for (size_t i = 0; i < keep.size(); ++i) {
        if (keep[i] >= n_rows_raw) {
            throw std::out_of_range("sensitivity block: row " + std::to_string(keep[i]) +
                                    " kept of " + std::to_string(n_rows_raw));
        }
        every_row = every_row && keep[i] == i;
    }
    if (every_row) {
        std::memcpy(dst, data.data(),
                    static_cast<size_t>(n_times) * n_rows_raw * row * sizeof(double));
        return out;
    }
    for (int t = 0; t < n_times; ++t) {
        const double *block = data.data() + static_cast<size_t>(t) * n_rows_raw * row;
        for (size_t r : keep) {
            std::memcpy(dst, block + r * row, row * sizeof(double));
            dst += row;
        }
    }
    return out;
}

// Issue #2553: the block itself, moved out of the result into the array, where
// the property of the same name copies it. `name` is that property's.
static py::array_t<double> take_sensitivity_block(bngsim::Result &r, const std::string &name) {
    using Block = bngsim::Result::SensitivityBlock;
    const auto every = [](int n) {
        std::vector<size_t> rows(static_cast<size_t>(n));
        std::iota(rows.begin(), rows.end(), size_t{0});
        return rows;
    };
    const bool ic = name.find("_ic_") != std::string::npos;
    Block which;
    std::vector<size_t> keep;
    if (name == "sensitivity_data" || name == "sensitivity_ic_data") {
        which = ic ? Block::SpeciesIc : Block::Species;
        for (auto i : r.reported_species_indices()) {
            keep.push_back(static_cast<size_t>(i));
        }
        if (keep.empty()) {
            keep = every(r.n_species());
        }
    } else if (name == "observable_sensitivity_data" || name == "observable_sensitivity_ic_data") {
        which = ic ? Block::ObservableIc : Block::Observable;
        keep = bngsim::public_observable_indices(r.observable_names());
    } else if (name == "expression_sensitivity_data" || name == "expression_sensitivity_ic_data") {
        which = ic ? Block::ExpressionIc : Block::Expression;
        keep = user_function_indices(r.expression_names());
    } else {
        throw py::value_error("no sensitivity block is named " + name);
    }
    auto held = std::make_unique<std::vector<double>>(r.take_sensitivities(which, keep));
    if (held->empty()) {
        return py::array_t<double>({0, 0, 0});
    }
    const int depth = ic ? r.n_sens_ic_species() : r.n_sens_params();
    double *data = held->data();
    auto capsule =
        py::capsule(held.get(), [](void *p) { delete static_cast<std::vector<double> *>(p); });
    held.release();
    return py::array_t<double>({static_cast<py::ssize_t>(r.n_times()),
                                static_cast<py::ssize_t>(keep.size()),
                                static_cast<py::ssize_t>(depth)},
                               data, capsule);
}

// ─── Helper: a (n_rows × depth) row-major matrix as a 2-D NumPy array ─────────
// GH #12. Empty/unpopulated buffers yield an empty (0, 0) array, matching the
// steady-state ``sensitivity_data`` accessor.
// A caller-supplied state vector for one of the public evaluators (issue #523):
// 1-D, exactly n_species long, or a ValueError naming both. Returns the
// contiguous float64 view the forcecast produced.
static const double *
state_arg(const bngsim::NetworkModel &model,
          const py::array_t<double, py::array::c_style | py::array::forcecast> &y,
          const char *what) {
    if (y.ndim() != 1)
        throw py::value_error(std::string(what) + ": expected a 1-D state vector, got " +
                              std::to_string(y.ndim()) + "-D");
    if (y.shape(0) != model.n_species())
        throw py::value_error(std::string(what) + ": expected " +
                              std::to_string(model.n_species()) + " species values, got " +
                              std::to_string(y.shape(0)));
    return y.data();
}

// A public evaluator reads the model at the (t, conc) it is given, which moves
// the model's clock to t; the clock goes back when the call returns, raised or
// not. Left at t, the next read of the model's time saw it: after a run to
// t = 4 in c := V0 + time, rhs(y, 0.0) left get_concentration reading the
// compartment at 3 for 7 (issue #1754).
struct KeepModelClock {
    bngsim::NetworkModel &model;
    double t;
    explicit KeepModelClock(bngsim::NetworkModel &m) : model(m), t(m.current_time()) {}
    ~KeepModelClock() { model.set_current_time(t); }
    KeepModelClock(const KeepModelClock &) = delete;
    KeepModelClock &operator=(const KeepModelClock &) = delete;
};

// A column-major n×n buffer (jac[j*n + i] = ∂f_i/∂x_j, the SUNDIALS layout every
// C++ fill writes) as a C-ordered (n, n) ndarray with J[i, j] = ∂f_i/∂x_j.
static py::array_t<double> colmajor_to_ndarray_2d(const std::vector<double> &jac, int n) {
    py::array_t<double> out({n, n});
    auto o = out.mutable_unchecked<2>();
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            o(i, j) = jac[static_cast<size_t>(j) * n + i];
    return out;
}

static py::array_t<double> matrix_to_ndarray_2d(const std::vector<double> &data, int depth) {
    if (data.empty() || depth == 0) {
        return py::array_t<double>(py::array::ShapeContainer{0, 0});
    }
    const int n_rows = static_cast<int>(data.size() / static_cast<size_t>(depth));
    auto *vec = new std::vector<double>(data);
    auto capsule = py::capsule(vec, [](void *p) { delete static_cast<std::vector<double> *>(p); });
    return py::array_t<double>(
        {n_rows, depth},
        {static_cast<py::ssize_t>(static_cast<size_t>(depth) * sizeof(double)),
         static_cast<py::ssize_t>(sizeof(double))},
        vec->data(), capsule);
}

// Like matrix_to_ndarray_2d but keeps only the rows in ``keep`` (drops the
// auto-generated _rateLawN function rows so the block aligns with the filtered
// ``expression_names`` a selector indexes into — the 2-D analogue of
// sens_block_to_ndarray_3d_rows for the steady-state output-sensitivity blocks).
static py::array_t<double> matrix_to_ndarray_2d_rows(const std::vector<double> &data, int depth,
                                                     const std::vector<size_t> &keep) {
    if (data.empty() || depth == 0 || keep.empty()) {
        return py::array_t<double>(py::array::ShapeContainer{0, 0});
    }
    const int n_rows = static_cast<int>(keep.size());
    auto *vec = new std::vector<double>();
    vec->reserve(static_cast<size_t>(n_rows) * depth);
    for (size_t r : keep) {
        const size_t rbase = r * static_cast<size_t>(depth);
        for (int d = 0; d < depth; ++d) {
            vec->push_back(data[rbase + static_cast<size_t>(d)]);
        }
    }
    auto capsule = py::capsule(vec, [](void *p) { delete static_cast<std::vector<double> *>(p); });
    return py::array_t<double>(
        {n_rows, depth},
        {static_cast<py::ssize_t>(static_cast<size_t>(depth) * sizeof(double)),
         static_cast<py::ssize_t>(sizeof(double))},
        vec->data(), capsule);
}

// Issue #693 — NetworkModel::EventCarry to and from Python: None, or
// (t, [trigger truth], [(event index, apply time, [frozen values])]). Where the run slid along a
// switch's surface (issue #2057), or ended as the state crossed the threshold of a trigger, there
// is a fourth: ([(surface, boundary)], [(event index, comparison, surface, side, band, residual)]).
static py::object event_carry_to_py(const bngsim::NetworkModel::EventCarry &c) {
    if (!c.valid)
        return py::none();
    py::list trig, pend;
    for (char v : c.trigger)
        trig.append(py::bool_(v != 0));
    for (const auto &pe : c.pending)
        pend.append(py::make_tuple(pe.event_idx, pe.apply_time, pe.frozen_values));
    if (c.slides.empty() && c.sides.empty())
        return py::make_tuple(c.t, trig, pend);
    py::list slides, sides;
    for (const auto &s : c.slides)
        slides.append(py::make_tuple(s.surface, s.boundary));
    for (const auto &s : c.sides)
        sides.append(
            py::make_tuple(s.event_idx, s.comparison, s.surface, s.side, s.band, s.residual));
    return py::make_tuple(c.t, trig, pend, py::make_tuple(slides, sides));
}

static bngsim::NetworkModel::EventCarry event_carry_from_py(const py::object &carry) {
    bngsim::NetworkModel::EventCarry c;
    if (carry.is_none())
        return c;
    auto tup = carry.cast<py::tuple>();
    if (tup.size() != 3 && tup.size() != 4)
        throw py::value_error("an event carry is None or (t, triggers, pending), with a fourth "
                              "where event_carry() gave one");
    c.valid = true;
    c.t = tup[0].cast<double>();
    for (auto v : tup[1].cast<py::list>())
        c.trigger.push_back(v.cast<bool>() ? 1 : 0);
    for (auto pe : tup[2].cast<py::list>()) {
        auto p = pe.cast<py::tuple>();
        if (p.size() != 3)
            throw py::value_error(
                "a pending execution is (event index, apply time, frozen values)");
        c.pending.push_back(bngsim::NetworkModel::CarriedEventExecution{
            p[0].cast<int>(), p[1].cast<double>(), p[2].cast<std::vector<double>>()});
    }
    if (tup.size() == 4) {
        using Slide = std::tuple<std::string, double>;
        using Side = std::tuple<int, int, std::string, int, double, double>;
        const auto [slides, sides] =
            tup[3].cast<std::tuple<std::vector<Slide>, std::vector<Side>>>();
        for (const auto &[surface, boundary] : slides)
            c.slides.push_back({surface, boundary});
        for (const auto &[event, comparison, surface, side, band, residual] : sides)
            c.sides.push_back({event, comparison, surface, side, band, residual});
    }
    return c;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Module definition
// ═══════════════════════════════════════════════════════════════════════════════

// ─── Codegen structure: one walk, two outputs (issue #820) ───────────────────
//
// codegen_data(), codegen_jacobian_plan() and functional_jacobian_context() are
// what the code generator reads, and the structural codegen cache key (#174) is
// a hash of the same three. The key used to be made by walking the Python dicts
// a value at a time (_codegen._canon_update): ~40 values a reaction, 2 s at
// 58k reactions, on every Simulator construction that compiles. Each accessor
// below is written once, over a sink: PySink builds the dict the generator
// reads, KeySink writes the bytes _canon_update would feed the hasher for it.
// A field cannot reach one without the other, so the key cannot miss a field of
// these three that the generator reads. The two exceptions are deliberate and
// named where they are made (kKeyStream): a parameter's value and a species'
// initial_amount reach the dict and not the key.
//
// The two are equal byte for byte, not merely both injective, so a key is the
// same whichever way it is made, and the Python walk stays as the test's
// reference (test_codegen_key_stream.py).
//
// KeySink writes in place, so a walk builds one container at a time: a list
// says how many items it will hold when it is opened, and a value is made
// where it is pushed or set, not ahead of time. KeySink throws if a walk
// breaks either rule. Nothing falls back to the Python walk then:
// compute_model_codegen_hash raises, and its callers key the .so on the
// generated source instead (#174's fallback), which is slow but never a wrong
// key.

namespace codegen_visit {

template <class> inline constexpr bool always_false = false;

// Builds the Python objects the accessors have always returned.
struct PySink {
    // Every field is built; KeySink leaves out the values the key drops.
    static constexpr bool kKeyStream = false;
    using Obj = py::object;
    using List = py::list;
    using Dict = py::dict;

    Obj boolean(bool v) { return py::bool_(v); }
    template <class I> Obj integer(I v) { return py::int_(v); }
    Obj real(double v) { return py::float_(v); }
    Obj str(std::string_view v) { return py::str(v.data(), v.size()); }
    List list(size_t) { return py::list(); }
    void push(List &l, Obj o) { l.append(std::move(o)); }
    Obj done(List &l) { return std::move(l); }
    Obj done_tuple(List &l) { return py::tuple(l); }
    Dict dict() { return py::dict(); }
    void set(Dict &d, std::string_view k, Obj o) { d[py::str(k.data(), k.size())] = std::move(o); }
    Obj done(Dict &d) { return std::move(d); }
    // Copied, so the emitter never materializes a Python int per entry.
    Obj int64_array(const std::vector<int64_t> &v) {
        return py::array_t<int64_t>(static_cast<py::ssize_t>(v.size()), v.data());
    }
};

// Writes what _codegen._canon_update feeds the hasher for the object PySink
// builds: type-tagged, length-prefixed, dict keys sorted, a float as its
// little-endian IEEE-754 bits.
class KeySink {
  public:
    static constexpr bool kKeyStream = true;
    struct Obj {}; // the value is already in the stream
    struct List {
        size_t id;
        size_t declared;
        size_t n = 0;
    };
    struct Dict {
        size_t id;
        size_t start;      // where the dict's fields begin in the stream
        size_t first;      // its first entry in fields_
        size_t cursor = 0; // where its next value begins
    };

    std::string out;

    Obj boolean(bool v) {
        out += v ? 'T' : 'F';
        return {};
    }
    template <class I> Obj integer(I v) {
        char buf[32];
        auto res = std::to_chars(buf, buf + sizeof buf, v);
        tagged('i', std::string_view(buf, static_cast<size_t>(res.ptr - buf)));
        return {};
    }
    Obj real(double v) {
        uint64_t bits;
        std::memcpy(&bits, &v, sizeof bits);
        char buf[9] = {'f'};
        for (int i = 0; i < 8; ++i)
            buf[1 + i] = static_cast<char>((bits >> (8 * i)) & 0xffu);
        out.append(buf, sizeof buf);
        return {};
    }
    Obj str(std::string_view v) {
        tagged('s', v);
        return {};
    }

    List list(size_t n) {
        out += '[';
        count(n);
        out += ':';
        open_.push_back(++serial_);
        return {serial_, n};
    }
    void push(List &l, Obj) {
        require_top(l.id);
        ++l.n;
    }
    Obj done(List &l) {
        require_top(l.id);
        if (l.n != l.declared)
            throw std::logic_error("codegen key stream: a list held a different number of items "
                                   "than it said it would");
        open_.pop_back();
        return {};
    }
    Obj done_tuple(List &l) { return done(l); }

    Dict dict() {
        open_.push_back(++serial_);
        return {serial_, out.size(), fields_.size(), out.size()};
    }
    // The value was just written, from where the last one ended.
    void set(Dict &d, std::string_view k, Obj) {
        require_top(d.id);
        fields_.push_back({k, d.cursor, out.size()});
        d.cursor = out.size();
    }
    // Sorted by key as Python sorts str: UTF-8 byte order is code point order.
    // A key set twice keeps the last value, as a dict does.
    Obj done(Dict &d) {
        require_top(d.id);
        if (d.cursor != out.size())
            throw std::logic_error("codegen key stream: a dict was closed with a value not set");
        open_.pop_back();
        auto first = fields_.begin() + static_cast<std::ptrdiff_t>(d.first);
        // Stable either way. Most dicts here have a handful of fields, which an
        // insertion sort orders without the buffer stable_sort allocates; a
        // function map can have tens of thousands.
        if (fields_.end() - first <= 32) {
            for (auto it = first; it != fields_.end(); ++it)
                for (auto j = it; j != first && j->key < (j - 1)->key; --j)
                    std::iter_swap(j, j - 1);
        } else {
            std::stable_sort(first, fields_.end(),
                             [](const Field &a, const Field &b) { return a.key < b.key; });
        }
        size_t n = 0;
        for (auto it = first; it != fields_.end(); ++it)
            if (it + 1 == fields_.end() || (it + 1)->key != it->key)
                ++n;
        scratch_.clear();
        scratch_ += '{';
        std::swap(out, scratch_);
        count(n);
        std::swap(out, scratch_);
        scratch_ += ':';
        for (auto it = first; it != fields_.end(); ++it) {
            if (it + 1 != fields_.end() && (it + 1)->key == it->key)
                continue;
            scratch_ += 's';
            std::swap(out, scratch_);
            count(it->key.size());
            std::swap(out, scratch_);
            scratch_ += ':';
            scratch_ += it->key;
            scratch_.append(out, it->begin, it->end - it->begin);
        }
        fields_.resize(d.first);
        out.resize(d.start);
        out += scratch_;
        return {};
    }
    // An array goes in as its dtype, its shape and its values.
    Obj int64_array(const std::vector<int64_t> &v) {
        out += 'a';
        str("int64");
        auto shape = list(1);
        push(shape, integer(v.size()));
        done(shape);
        auto vals = list(v.size());
        for (int64_t x : v)
            push(vals, integer(x));
        done(vals);
        return {};
    }

    bool closed() const { return open_.empty(); }

  private:
    struct Field {
        std::string_view key;
        size_t begin, end;
    };
    std::vector<Field> fields_;
    std::vector<size_t> open_;
    size_t serial_ = 0;
    std::string scratch_;

    void count(size_t n) {
        char buf[32];
        auto res = std::to_chars(buf, buf + sizeof buf, n);
        out.append(buf, static_cast<size_t>(res.ptr - buf));
    }
    void tagged(char tag, std::string_view payload) {
        out += tag;
        count(payload.size());
        out += ':';
        out += payload;
    }
    void require_top(size_t id) const {
        if (open_.empty() || open_.back() != id)
            throw std::logic_error("codegen key stream: a walk wrote into a container that was "
                                   "not the innermost one open");
    }
};

// One value, by its C++ type, as pybind11 would cast it.
template <class S, class T> typename S::Obj val(S &s, const T &v) {
    if constexpr (std::is_same_v<T, bool>)
        return s.boolean(v);
    else if constexpr (std::is_integral_v<T>)
        return s.integer(v);
    else if constexpr (std::is_floating_point_v<T>)
        return s.real(static_cast<double>(v));
    else if constexpr (std::is_convertible_v<const T &, std::string_view>)
        return s.str(std::string_view(v));
    else
        static_assert(always_false<T>, "no codegen_visit encoding for this type");
}

template <class S, class T> typename S::Obj seq(S &s, const std::vector<T> &v) {
    auto l = s.list(v.size());
    for (const auto &x : v)
        s.push(l, val(s, x));
    return s.done(l);
}

// A two-tuple. Its items are made one after the other, not as two arguments of
// one call, whose order C++ leaves open.
template <class S, class A, class B> typename S::Obj pair(S &s, const A &a, const B &b) {
    if constexpr (S::kKeyStream) {
        auto t = s.list(2);
        s.push(t, val(s, a));
        s.push(t, val(s, b));
        return s.done_tuple(t);
    } else {
        return py::make_tuple(val(s, a), val(s, b));
    }
}

// codegen_data(): the model as the code generator reads it.
template <class S> typename S::Obj codegen_data(const bngsim::NetworkModel &m, S &s) {
    auto d = s.dict();

    // Parameters: [{name, value, is_const, expression}, ...]
    // is_const / expression let the model-based sensitivity codegen
    // chain-rule through derived rate constants like the .net path
    // does (closes #15).
    const auto &params = m.parameters();
    auto param_list = s.list(params.size());
    for (const auto &p : params) {
        auto pd = s.dict();
        s.set(pd, "name", val(s, p.name));
        // The one value the key leaves out: the generated C reads a parameter
        // from p[] at run time, which is what lets one .so serve every point of
        // a fit. (The issue #68 switch gate, the one place a value can still
        // decide the source, goes into the key as its verdict instead.)
        if constexpr (!S::kKeyStream)
            s.set(pd, "value", val(s, p.value));
        s.set(pd, "is_const", val(s, !p.is_expression));
        s.set(pd, "expression", val(s, p.expression));
        s.push(param_list, s.done(pd));
    }
    s.set(d, "parameters", s.done(param_list));

    // Species: [(name, fixed, volume_factor, amount_valued), ...]
    const auto &species = m.species();
    auto sp_list = s.list(species.size());
    for (const auto &sp : species) {
        auto sd = s.dict();
        s.set(sd, "name", val(s, sp.name));
        s.set(sd, "fixed", val(s, sp.fixed));
        s.set(sd, "volume_factor", val(s, sp.volume_factor));
        s.set(sd, "amount_valued", val(s, sp.amount_valued));
        s.set(sd, "reported", val(s, sp.reported));                         // GH #71
        s.set(sd, "ode_live_volume_idx0", val(s, sp.ode_live_volume_idx0)); // GH #144 case 4
        s.set(sd, "report_rateof_amount", val(s, sp.report_rateof_amount)); // GH #231 sub-cluster 3
        s.set(sd, "continuous", val(s, sp.continuous));                     // issue #718
        // (#170) Which parameter `volume_factor` IS, so the emitter can
        // write `p[k]` where it used to write the number. -1 ⇒ no
        // parameter (a `.net` species, or a promoted compartment).
        s.set(sd, "volume_param_idx0", val(s, sp.volume_param_idx0));
        // The declared amount a volume write re-divides (#170), only when set.
        // It is exported for make_subset_model; no emitter reads it, and as a
        // value it would split one source into a key per initial condition.
        if constexpr (!S::kKeyStream)
            if (!std::isnan(sp.initial_amount))
                s.set(sd, "initial_amount", val(s, sp.initial_amount));
        s.push(sp_list, s.done(sd));
    }
    s.set(d, "species", s.done(sp_list));

    // Observables: [(name, [(species_idx_0based, factor), ...]), ...]
    const auto &observables = m.observables();
    auto obs_list = s.list(observables.size());
    for (const auto &o : observables) {
        auto od = s.dict();
        s.set(od, "name", val(s, o.name));
        auto entries = s.list(o.entries.size());
        // Convert 1-based species index to 0-based
        for (const auto &e : o.entries)
            s.push(entries, pair(s, e.species_index - 1, e.factor));
        s.set(od, "entries", s.done(entries));
        s.push(obs_list, s.done(od));
    }
    s.set(d, "observables", s.done(obs_list));

    // Functions: [(name, expression), ...]
    const auto &functions = m.functions();
    auto func_list = s.list(functions.size());
    for (const auto &f : functions) {
        auto fd = s.dict();
        s.set(fd, "name", val(s, f.name));
        s.set(fd, "expression", val(s, f.expression));
        // GH #333: the expression the VALUE is computed from, when it
        // differs from the declared one. Empty for every function the
        // zero-base logarithm guard did not rewrite. The RHS emitter
        // prefers it; every emitter that DIFFERENTIATES keeps reading
        // "expression", which is the smooth declared law.
        s.set(fd, "eval_expression", val(s, f.eval_expression));
        // Issue #1186: read only by event assignments, so the emitted
        // right-hand side leaves it out.
        s.set(fd, "deferred", val(s, f.deferred));
        s.push(func_list, s.done(fd));
    }
    s.set(d, "functions", s.done(func_list));
    // How many probes more than one the right-hand side makes for
    // a derivative that reads a nested rateOf, which the emitted
    // one has to make as well (lanl/bngsim#991); and how many more
    // a refresh of the rateOf buffer makes at a row, a stop or an
    // event, which counts what anything reads.
    s.set(d, "rateof_flow_nesting", val(s, m.rateof_flow_nesting()));
    s.set(d, "rateof_nesting", val(s, m.rateof_nesting()));
    // ...and why there is no right-hand side to emit at all, where
    // derivatives read each other's rateOf in a ring.
    s.set(d, "rateof_ring_refusal", val(s, m.rateof_ring_refusal()));

    // Reactions: [(type, function_name, stat_factor, reactants_0based,
    // products_0based), ...]
    const auto &reactions = m.reactions();
    auto rxn_list = s.list(reactions.size());
    const auto present = [](const std::vector<int> &v) {
        return static_cast<size_t>(std::count_if(v.begin(), v.end(), [](int i) { return i > 0; }));
    };
    for (const auto &r : reactions) {
        auto rd = s.dict();
        // Rate law type as string
        switch (r.rate_law_type) {
        case bngsim::RateLawType::Elementary:
            s.set(rd, "type", s.str("elementary"));
            break;
        case bngsim::RateLawType::Functional:
            s.set(rd, "type", s.str("functional"));
            break;
        case bngsim::RateLawType::MichaelisMenten:
            s.set(rd, "type", s.str("mm"));
            break;
        }
        s.set(rd, "function_name", val(s, r.function_name));
        s.set(rd, "stat_factor", val(s, r.stat_factor));
        s.set(rd, "apply_species_factor", val(s, r.apply_species_factor));
        s.set(rd, "ssa_volume_factor", val(s, r.ssa_volume_factor));
        s.set(rd, "per_species_volume_scaling", val(s, r.per_species_volume_scaling));
        s.set(rd, "is_rate_rule_ode", val(s, r.is_rate_rule_ode));
        s.set(rd, "ssa_live_volume_idx0", val(s, r.ssa_live_volume_idx0));
        s.set(rd, "ssa_live_volume_exp", val(s, r.ssa_live_volume_exp));
        // GH #144 case 4: cross-compartment SSA live-volume terms.
        auto live_terms = s.list(r.ssa_live_volume_terms.size());
        for (const auto &lt : r.ssa_live_volume_terms) {
            auto td = s.dict();
            s.set(td, "live_idx0", val(s, lt.live_idx0));
            s.set(td, "v_static", val(s, lt.v_static));
            s.set(td, "exp", val(s, lt.exp));
            s.push(live_terms, s.done(td));
        }
        s.set(rd, "ssa_live_volume_terms", s.done(live_terms));
        // Exported only when set, so a model without them keeps its
        // structural codegen key.
        if (r.ssa_volume_param_idx0 >= 0)
            s.set(rd, "ssa_volume_param_idx0", val(s, r.ssa_volume_param_idx0)); // #170
        if (!r.ssa_falling_factorial.empty()) {
            auto ff = s.list(r.ssa_falling_factorial.size());
            for (const auto &[si, mult] : r.ssa_falling_factorial)
                s.push(ff, pair(s, si, mult));
            s.set(rd, "ssa_falling_factorial", s.done(ff));
        }
        s.set(rd, "ode_only", val(s, r.ode_only));
        // Convert 1-based indices to 0-based, filter nulls (0 in 1-based)
        auto reactants = s.list(present(r.reactant_indices));
        for (int idx : r.reactant_indices)
            if (idx > 0)
                s.push(reactants, val(s, idx - 1));
        s.set(rd, "reactants", s.done(reactants));
        auto products = s.list(present(r.product_indices));
        for (int idx : r.product_indices)
            if (idx > 0)
                s.push(products, val(s, idx - 1));
        s.set(rd, "products", s.done(products));
        // Rate law parameter indices (0-based) for Elementary/MM
        auto rate_params = s.list(r.rate_law_param_indices.size());
        for (int idx : r.rate_law_param_indices)
            s.push(rate_params, val(s, idx - 1)); // 1-based to 0-based
        s.set(rd, "rate_param_indices", s.done(rate_params));
        s.push(rxn_list, s.done(rd));
    }
    s.set(d, "reactions", s.done(rxn_list));

    // Table functions: [{name, index_kind, index_param_idx,
    // index_obs_idx, index_func_idx, step}, ...] in dispatch-id
    // order. Lets the model-based codegen path emit
    //   data->tfun_eval(tf_id, idx_c, data->tfun_ctx)
    // for any BNGL function whose name appears here. Empty
    // for SBML/Antimony models without tfuns.
    const auto specs = m.table_function_specs();
    auto tf_list = s.list(specs.size());
    for (const auto &spec : specs) {
        auto td = s.dict();
        s.set(td, "name", val(s, spec.name));
        s.set(td, "index_kind", val(s, spec.index_kind));
        s.set(td, "index_param_idx", val(s, spec.index_param_idx));
        s.set(td, "index_obs_idx", val(s, spec.index_obs_idx));
        s.set(td, "index_func_idx", val(s, spec.index_func_idx));
        s.set(td, "step", val(s, spec.step));
        s.push(tf_list, s.done(td));
    }
    s.set(d, "table_functions", s.done(tf_list));

    return s.done(d);
}

// codegen_jacobian_plan(): dense analytical-Jacobian scatter plan for the
// codegen .so (GH #76 Task 4). Serializes exactly what NetworkModel::
// fill_dense_analytical_jacobian iterates for the Elementary + MM blocks — rows
// pre-resolved through the CSC sparsity so the Python emitter never sees CSC
// indices. The Functional contributions are NOT serialized here: the codegen
// emitter reconstructs them from functional_jacobian_context() the same way
// attach_functional_jacobian does (the derivative *math* lives in the Python
// symbolic core, not in the compiled ExprTk eval_ids). `available` mirrors
// analytical_jacobian_complete() so the emitter only emits when the
// interpreted analytical Jacobian is itself complete; nnz/density/has_klu let
// the emitter skip models that take the sparse KLU path (dense codegen
// Jacobian is the only path wired so far).
template <class S> typename S::Obj codegen_jacobian_plan(const bngsim::NetworkModel &self, S &s) {
    auto out = s.dict();
    const bool avail = self.analytical_jacobian_complete();
    const int ns = self.n_species();
    const auto &sp = self.jacobian_sparsity();
    s.set(out, "available", val(s, avail));
    s.set(out, "n_species", val(s, ns));
    s.set(out, "nnz", val(s, sp.nnz));
    s.set(out, "density", val(s, sp.density));
#ifdef BNGSIM_HAS_KLU
    s.set(out, "has_klu", s.boolean(true));
#else
    s.set(out, "has_klu", s.boolean(false));
#endif
    // The route the solver takes with default options — the shared rule,
    // LU-fill test included — so the emitter builds the Jacobian shape
    // that will be factored rather than re-deriving the rule.
    s.set(out, "routes_sparse",
          val(s, bngsim::route_to_sparse_linear_solver(sp, ns, "auto", false, false,
                                                       bngsim::routing_lu_fill(self, ns, "auto"))));
    if (!avail) {
        for (const char *k : {"elementary", "mm", "fixed_rows"}) {
            auto empty = s.list(0);
            s.set(out, k, s.done(empty));
        }
        return s.done(out);
    }
    // GH #162: CSC structure for the sparse codegen emitter. The
    // Functional scatter and fixed-row zeroing map (col, row) →
    // data index — the dense path's pre-resolved rows discard the
    // index, and Elementary/MM carry theirs via affected_csc below.
    // Exposed as int64 arrays (copied) so the emitter never
    // materializes nnz Python ints for the columns it skips.
    s.set(out, "col_ptrs", s.int64_array(sp.col_ptrs));
    s.set(out, "row_indices", s.int64_array(sp.row_indices));

    const auto &ajd = self.analytical_jacobian();
    // Elementary mass-action closed-form scatter (mirrors the
    // first block of fill_dense_analytical_jacobian).
    const auto scattered = [](const auto &rt) {
        return rt.rate_param_idx0 >= 0 && !rt.reactants.empty();
    };
    auto elem = s.list(
        static_cast<size_t>(std::count_if(ajd.reactions.begin(), ajd.reactions.end(), scattered)));
    for (const auto &rt : ajd.reactions) {
        if (!scattered(rt))
            continue;
        auto rd = s.dict();
        s.set(rd, "rate_param_idx0", val(s, rt.rate_param_idx0));
        s.set(rd, "stat_factor", val(s, rt.stat_factor));
        s.set(rd, "amount_factor", val(s, rt.amount_factor));
        // (#170 stage 2) The same amount factors, in the same fold
        // order, tagged with the compartment-size parameter each
        // came from — so the emitted C can read a written volume
        // instead of baking this load's. Empty (the pre-#170 shape)
        // unless at least one is live, in which case the emitter
        // keeps using the folded `amount_factor` above.
        auto avt = s.list(rt.amount_volume_terms.size());
        for (const auto &[k, v] : rt.amount_volume_terms)
            s.push(avt, pair(s, k, v));
        s.set(rd, "amount_volume_terms", s.done(avt));
        auto reactants = s.list(rt.reactants.size());
        for (const auto &pr : rt.reactants) {
            auto prd = s.dict();
            s.set(prd, "species_idx", val(s, pr.species_idx));
            s.set(prd, "multiplicity", val(s, pr.multiplicity));
            auto others = s.list(pr.others.size());
            for (const auto &o : pr.others)
                s.push(others, pair(s, o.species_idx, o.multiplicity));
            s.set(prd, "others", s.done(others));
            auto affected = s.list(pr.affected.size());
            for (const auto &[csc, stoich] : pr.affected)
                s.push(affected, pair(s, static_cast<int>(sp.row_indices[csc]), stoich));
            s.set(prd, "affected", s.done(affected));
            // GH #162: raw CSC data index for the sparse emitter
            // (jac_data[csc] += …) — the dense path keeps the
            // pre-resolved row above.
            auto affected_csc = s.list(pr.affected.size());
            for (const auto &[csc, stoich] : pr.affected)
                s.push(affected_csc, pair(s, static_cast<int64_t>(csc), stoich));
            s.set(prd, "affected_csc", s.done(affected_csc));
            s.push(reactants, s.done(prd));
        }
        s.set(rd, "reactants", s.done(reactants));
        s.push(elem, s.done(rd));
    }
    s.set(out, "elementary", s.done(elem));

    // Michaelis–Menten (tQSSA) closed-form scatter (second block).
    auto mm = s.list(ajd.mm_reactions.size());
    for (const auto &mt : ajd.mm_reactions) {
        auto md = s.dict();
        s.set(md, "e_idx", val(s, mt.e_idx));
        s.set(md, "s_idx", val(s, mt.s_idx));
        s.set(md, "kcat_param_idx0", val(s, mt.kcat_param_idx0));
        s.set(md, "km_param_idx0", val(s, mt.km_param_idx0));
        s.set(md, "stat_factor", val(s, mt.stat_factor));
        const auto rows = [&](const auto &affected) {
            auto l = s.list(affected.size());
            for (const auto &[csc, coeff] : affected)
                s.push(l, pair(s, static_cast<int>(sp.row_indices[csc]), coeff));
            return s.done(l);
        };
        const auto cscs = [&](const auto &affected) {
            auto l = s.list(affected.size());
            for (const auto &[csc, coeff] : affected)
                s.push(l, pair(s, static_cast<int64_t>(csc), coeff));
            return s.done(l);
        };
        s.set(md, "e_affected", rows(mt.e_affected));
        s.set(md, "s_affected", rows(mt.s_affected));
        s.set(md, "e_affected_csc", cscs(mt.e_affected));
        s.set(md, "s_affected_csc", cscs(mt.s_affected));
        s.push(mm, s.done(md));
    }
    s.set(out, "mm", s.done(mm));

    // Fixed (boundary-condition) species rows (final block).
    const auto &species = self.species();
    auto fixed_rows = s.list(static_cast<size_t>(std::count_if(
        species.begin(), species.end(), [](const auto &x) { return static_cast<bool>(x.fixed); })));
    for (int i = 0; i < static_cast<int>(species.size()); ++i)
        if (species[i].fixed)
            s.push(fixed_rows, val(s, i));
    s.set(out, "fixed_rows", s.done(fixed_rows));
    return s.done(out);
}

// functional_jacobian_context(): what the Python differentiator reads (GH #76).
template <class S>
typename S::Obj functional_jacobian_context(const bngsim::NetworkModel &self, S &s) {
    const auto ctx = self.functional_jacobian_context();
    auto out = s.dict();
    auto rxns = s.list(ctx.functional_reactions.size());
    for (const auto &r : ctx.functional_reactions) {
        auto d = s.dict();
        s.set(d, "rxn_idx", val(s, r.rxn_idx));
        s.set(d, "rate_expr", val(s, r.rate_expr));
        s.set(d, "apply_species_factor", val(s, r.apply_species_factor));
        s.set(d, "reactant_idx0", seq(s, r.reactant_idx0));
        s.set(d, "product_idx0", seq(s, r.product_idx0));
        s.set(d, "stat_factor", val(s, r.stat_factor));
        s.set(d, "per_species_volume_scaling", val(s, r.per_species_volume_scaling));
        s.push(rxns, s.done(d));
    }
    s.set(out, "functional_reactions", s.done(rxns));
    auto fmap = s.dict();
    for (const auto &kv : ctx.function_map)
        s.set(fmap, kv.first, val(s, kv.second));
    s.set(out, "function_map", s.done(fmap));
    auto obs = s.list(ctx.observables.size());
    for (const auto &ob : ctx.observables) {
        auto t = s.list(2);
        s.push(t, val(s, ob.first));
        auto entries = s.list(ob.second.size());
        for (const auto &e : ob.second)
            s.push(entries, pair(s, e.first, e.second));
        s.push(t, s.done(entries));
        s.push(obs, s.done_tuple(t));
    }
    s.set(out, "observables", s.done(obs));
    auto smeta = s.list(ctx.species_meta.size());
    for (const auto &sm : ctx.species_meta)
        s.push(smeta, pair(s, sm.first, sm.second));
    s.set(out, "species_meta", s.done(smeta));
    s.set(out, "species_volume_param", seq(s, ctx.species_volume_param));
    s.set(out, "constant_names", seq(s, ctx.constant_names));
    return s.done(out);
}

} // namespace codegen_visit

namespace {
// Issue #1235 — what `with _CNumericLocale():` holds: "C" for LC_NUMERIC on the
// calling thread from __enter__ to __exit__, for libantimony, whose parse reads
// numbers in the C locale. Per thread, where locale.setlocale would switch the
// whole process under every other thread.
struct CNumericLocaleBlock {
    std::optional<bngsim::ScopedCNumericLocale> scope;
};
} // namespace

// Issue #2018: a stop condition the engine decides without Python, as
// bngsim._stop_in_run.screen_program writes it: a program for g, which the
// condition holds exactly where g > 0 (strict) or g >= 0, wherever g is not
// NaN (where it is, Python decides).
struct StopScreen {
    std::vector<bngsim::StopRootOp> program;
    bool strict = true;
};

// g at a row, from the time and the state and observables the check is handed,
// by the operations the condition's own evaluation does, in its order. NaN,
// which leaves the row to Python, where the program reads a column the row
// does not have or does anything a screen does not (a power).
static double screen_value(const StopScreen &screen, double t, const double *x, int n_x,
                           const double *obs, int n_obs, std::vector<double> &stack) {
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    stack.clear();
    for (const bngsim::StopRootOp &op : screen.program) {
        switch (op.kind) {
        case bngsim::StopRootOp::Const:
            stack.push_back(op.value);
            break;
        case bngsim::StopRootOp::Observable:
            if (op.index < 0 || op.index >= n_obs)
                return kNaN;
            stack.push_back(obs[op.index]);
            break;
        case bngsim::StopRootOp::Species:
            if (op.index < 0 || op.index >= n_x)
                return kNaN;
            stack.push_back(x[op.index]);
            break;
        case bngsim::StopRootOp::Time:
            stack.push_back(t);
            break;
        case bngsim::StopRootOp::Neg:
            if (stack.empty())
                return kNaN;
            stack.back() = -stack.back();
            break;
        case bngsim::StopRootOp::Add:
        case bngsim::StopRootOp::Sub:
        case bngsim::StopRootOp::Mul:
        case bngsim::StopRootOp::Div: {
            if (stack.size() < 2)
                return kNaN;
            const double b = stack.back();
            stack.pop_back();
            double &a = stack.back();
            if (op.kind == bngsim::StopRootOp::Add)
                a = a + b;
            else if (op.kind == bngsim::StopRootOp::Sub)
                a = a - b;
            else if (op.kind == bngsim::StopRootOp::Mul)
                a = a * b;
            else
                a = a / b;
            break;
        }
        default:
            return kNaN;
        }
    }
    return stack.size() == 1 ? stack.back() : kNaN;
}

// The screens a check carries (its `screens` attribute: (program, strict)
// pairs, one per condition it asks), or none, where any is not one a screen
// can be.
static std::vector<StopScreen> stop_screens_of(const py::object &fn) {
    std::vector<StopScreen> out;
    if (!py::hasattr(fn, "screens")) {
        return out;
    }
    for (const py::handle item : fn.attr("screens")) {
        const auto [program, strict] =
            item.cast<std::pair<std::vector<std::tuple<int, int, double>>, bool>>();
        StopScreen screen;
        screen.strict = strict;
        for (const auto &[kind, index, value] : program) {
            if (kind < bngsim::StopRootOp::Const || kind > bngsim::StopRootOp::Neg) {
                return {};
            }
            bngsim::StopRootOp op;
            op.kind = kind;
            op.index = index;
            op.value = value;
            screen.program.push_back(op);
        }
        out.push_back(std::move(screen));
    }
    return out;
}

// Whether any screen is on the side its condition may hold on at this row (a
// NaN may). A plain function, not a lambda inside the check: MSVC failed with
// an internal compiler error (C1001) on a thread_local inside the check's
// lambda read from a generic lambda nested in it.
static bool a_screen_may_hold(const std::vector<StopScreen> &screens, double t, const double *x,
                              int n_x, const double *obs, int n_obs) {
    thread_local std::vector<double> stack;
    for (const StopScreen &s : screens) {
        const double g = screen_value(s, t, x, n_x, obs, n_obs, stack);
        if (!(s.strict ? g <= 0.0 : g < 0.0)) {
            return true;
        }
    }
    return false;
}

// Issue #2018: a Python stop check as the engines call it. Python is given
// the row, its time, the state entries and observables at the columns named
// (each a copy, as a numpy array), and whether the row is a stop root's, and
// returns whether a condition is met there. The callable is held through a
// shared pointer whose last owner takes the GIL to drop it, so the options
// can be copied by a run with the GIL released.
//
// Where the check carries a screen for each condition it asks, a row at which
// every screen is on its side that does not hold is not met, and Python is not
// called: the GIL, two arrays and an eval per row were 2 us, a
// run of 1e5 rows 0.2 s, for a condition that held at none of them.
static bngsim::StopCheck make_stop_check(py::object fn, std::vector<int> species_cols,
                                         std::vector<int> obs_cols) {
    if (fn.is_none()) {
        return nullptr;
    }
    std::vector<StopScreen> screens = stop_screens_of(fn);
    std::shared_ptr<py::object> held(new py::object(std::move(fn)), [](py::object *p) {
        py::gil_scoped_acquire acquire;
        delete p;
    });
    return [held, species_cols = std::move(species_cols), obs_cols = std::move(obs_cols),
            screens = std::move(screens)](int row, double t, const double *x, int n_x,
                                          const double *obs, int n_obs, bool at_root) -> bool {
        if (!screens.empty() && !a_screen_may_hold(screens, t, x, n_x, obs, n_obs)) {
            return false;
        }
        const auto pick = [](const std::vector<int> &cols, const double *from, int n,
                             const char *what) {
            py::array_t<double> out(static_cast<py::ssize_t>(cols.size()));
            double *o = out.mutable_data();
            for (std::size_t k = 0; k < cols.size(); ++k) {
                const int j = cols[k];
                if (j < 0 || j >= n) {
                    throw std::out_of_range(std::string("stop check: ") + what + " column " +
                                            std::to_string(j) + " is outside the run's " +
                                            std::to_string(n));
                }
                o[k] = from[j];
            }
            return out;
        };
        py::gil_scoped_acquire acquire;
        py::array_t<double> xs = pick(species_cols, x, n_x, "state");
        py::array_t<double> os = pick(obs_cols, obs, n_obs, "observable");
        return (*held)(row, t, xs, os, at_root).cast<bool>();
    };
}

// Issue #2018: stop roots as Python hands them, one (program, side, holds) per
// root: the program a list of (kind, index, value) operations; the side, +1 or
// -1, a g of exactly 0 reads as (StopRoot::at_zero), or 0 for none; and the sign
// of g where the condition holds, +1 or -1 (bngsim._stop_in_run).
using StopRootSpec = std::tuple<std::vector<std::tuple<int, int, double>>, double, double>;

// Issue #1339: a pole guard as Python hands it (bngsim._pole_guards.PoleGuard
// .as_spec): its numerator's and denominator's programs, each a list of
// (kind, index, value) operations, and the owner and texts its refusal names.
using PoleGuardSpec =
    std::tuple<std::vector<std::tuple<int, int, double>>, std::vector<std::tuple<int, int, double>>,
               std::string, std::string, std::string,
               std::vector<std::vector<std::tuple<int, int, double>>>>;

static std::vector<bngsim::StopRoot> stop_roots_from(const std::vector<StopRootSpec> &roots) {
    std::vector<bngsim::StopRoot> out;
    out.reserve(roots.size());
    for (const auto &[program, side, holds] : roots) {
        bngsim::StopRoot root;
        if (side != 0.0 && side != 1.0 && side != -1.0) {
            throw std::invalid_argument("set_stop_roots: a root's side is +1, -1 or 0, not " +
                                        std::to_string(side));
        }
        if (holds != 1.0 && holds != -1.0) {
            throw std::invalid_argument("set_stop_roots: a condition holds on the side +1 or -1 "
                                        "of its root, not " +
                                        std::to_string(holds));
        }
        root.holds = holds;
        // The least normal double: below any g that is not 0 but a denormal.
        root.at_zero = side * (std::numeric_limits<double>::min)(); // (): a Windows min macro
        root.program.reserve(program.size());
        for (const auto &[kind, index, value] : program) {
            bngsim::StopRootOp op;
            op.kind = kind;
            op.index = index;
            op.value = value;
            root.program.push_back(op);
        }
        out.push_back(std::move(root));
    }
    return out;
}

// The tree's printer (issue #1921): every text ExprTkEvaluator::compile() is
// given, read by bngsim._expr_engine.engine_text with the evaluator's names.
namespace {

// The names the printer is handed, for the length of one call: what the
// handle points at is a temporary of compile(), so the handle is cleared when
// the call returns, and a view kept past it (a traceback's frame) refuses to
// be read rather than read freed memory.
struct ExpressionNamesHandle {
    const bngsim::ExpressionNames *names = nullptr;

    const bngsim::ExpressionNames &get() const {
        if (names == nullptr) {
            throw std::runtime_error("these names were an evaluator's for one compile, now over");
        }
        return *names;
    }
};

// An exception the printer meets that is no refusal of the text, and that
// the printer's own code did not raise, is not the text's: an interrupt, an
// exception a signal handler raised (Python runs a handler wherever the main
// thread runs Python, inside the printer too), SystemExit, one another thread
// raised in this one. Taken for a refusal, it would fail the load, or be
// swallowed where a failed compile is kept (a state switch's lazy compile
// keeps it for the model's life). So it is raised again when the engine
// returns to Python, as one that arrives during a load or a run always waited
// for, and the text is left to the engine's own reading
// (ExpressionPrinterUnavailable), as is every text compiled before then.

// Python's main thread, where signal handlers run: set as the module loads.
unsigned long main_thread_ident = 0;
// The files of the printer's own code.
py::object *printer_files = nullptr;

// The exception met on the main thread, with no traceback, until the pending
// call raises it. Read and written with Python's lock held.
py::object *deferred = nullptr;
bool deferred_scheduled = false;

int raise_deferred(void *) {
    deferred_scheduled = false;
    if (deferred == nullptr) {
        return 0;
    }
    py::object exc = std::move(*deferred);
    delete deferred;
    deferred = nullptr;
    PyErr_SetObject(reinterpret_cast<PyObject *>(Py_TYPE(exc.ptr())), exc.ptr());
    return -1;
}

void schedule_deferred() {
    if (deferred != nullptr && !deferred_scheduled &&
        Py_AddPendingCall(raise_deferred, nullptr) == 0) {
        deferred_scheduled = true;
    }
}

// Whether the innermost frame `e` passed through is the printer's own code:
// where a signal handler written in Python raised it, that frame is the
// handler's.
bool raised_by_the_printer(const py::error_already_set &e) {
    py::handle tb = e.trace();
    if (!tb || tb.is_none() || printer_files == nullptr) {
        return true;
    }
    while (true) {
        py::handle next = tb.attr("tb_next");
        if (next.is_none()) {
            break;
        }
        tb = next;
    }
    py::object file = tb.attr("tb_frame").attr("f_code").attr("co_filename");
    return printer_files->contains(file);
}

// Raise `e` again when the engine returns to Python. False where it is the
// compile's failure instead: an Exception with a message that the printer's
// own code raised (a bug). Another thread raises its exception into this one
// as a class, which has no arguments (PyThreadState_SetAsyncExc), wherever this
// one happens to be, the printer included; a signal handler raises its own in
// a frame of its own, on the main thread.
bool raise_again_later(const py::error_already_set &e) {
    const bool exception = PyErr_GivenExceptionMatches(e.type().ptr(), PyExc_Exception) != 0;
    const bool bare = py::len(e.value().attr("args")) == 0;
    if (PyThread_get_thread_ident() != main_thread_ident) {
        if (exception && !bare) {
            return false;
        }
        // As the class it was raised as.
        PyThreadState_SetAsyncExc(PyThread_get_thread_ident(), e.type().ptr());
        return true;
    }
    if (exception && !bare && raised_by_the_printer(e)) {
        return false;
    }
    // Without the printer's frames: they hold a view of names that are gone.
    PyException_SetTraceback(e.value().ptr(), Py_None);
    PyException_SetContext(e.value().ptr(), nullptr);
    delete deferred;
    deferred = new py::object(e.value());
    schedule_deferred();
    return true;
}

} // namespace

static bngsim::ExpressionPrint tree_printer(const std::string &text,
                                            const bngsim::ExpressionNames &names) {
    py::gil_scoped_acquire gil;
    if (deferred != nullptr && PyThread_get_thread_ident() == main_thread_ident) {
        // An exception waits for the engine to return to Python; until then,
        // nothing runs Python here (raise_again_later).
        schedule_deferred();
        throw bngsim::ExpressionPrinterUnavailable();
    }
    // Never freed: they would be released after the interpreter is gone.
    static py::object *engine = nullptr;
    static py::object *refusal = nullptr;
    py::object handle = py::cast(ExpressionNamesHandle{&names});
    auto &held = handle.cast<ExpressionNamesHandle &>();
    struct Clear {
        ExpressionNamesHandle &h;
        ~Clear() { h.names = nullptr; }
    } clear{held};
    try {
        if (engine == nullptr) {
            py::object module = py::module_::import("bngsim._expr_engine");
            py::object tree = py::module_::import("bngsim._expr_tree");
            printer_files =
                new py::object(py::make_tuple(module.attr("__file__"), tree.attr("__file__")));
            refusal = new py::object(module.attr("ExpressionSyntaxError"));
            engine = new py::object(std::move(module));
        }
        py::tuple got = engine->attr("engine_print")(text, handle);
        bngsim::ExpressionPrint print;
        print.text = got[0].cast<std::string>();
        for (py::handle answer : got[1]) {
            py::tuple a = answer.cast<py::tuple>();
            print.answers.push_back({a[0].cast<std::string>().front(), a[1].cast<std::string>(),
                                     a[2].cast<std::string>()});
        }
        return print;
    } catch (py::error_already_set &e) {
        if (refusal != nullptr && e.matches(refusal->ptr())) {
            // A refusal reads as its message, which quotes the text and says
            // what in it is no rate law.
            throw std::runtime_error(std::string(py::str(e.value())));
        }
        if (raise_again_later(e)) {
            throw bngsim::ExpressionPrinterUnavailable();
        }
        throw std::runtime_error(std::string(py::str(e.type().attr("__name__"))) + ": " +
                                 std::string(py::str(e.value())));
    }
}

PYBIND11_MODULE(_bngsim_core, m) {
    m.doc() = "bngsim C++ engine bindings (low-level)";

    // Note: Exception types are defined in Python (_exceptions.py), not here.
    // The Python wrapper layer catches C++ std::runtime_error / std::invalid_argument
    // and re-raises as bngsim.ModelError / ParameterError / SimulationError.
    //
    // Exceptions, translated here: bngsim::TimeoutError,
    // bngsim::SparseJacobianUnavailable, bngsim::TimeSpanOutOfReach,
    // bngsim::SensitivityUnsupported and its
    // bngsim::SensitivityRefusedForParameters.
    // The Python-side `SimulationTimeout` class carries `timeout` and
    // `elapsed` attributes which the wrapper layer can't reconstruct from a
    // generic RuntimeError message — those would round-trip lossily. We
    // translate it directly so the attributes survive.
    // `SparseJacobianUnavailableError` is a refusal by name (issue #1313),
    // which a caller tells from a solver failure by its type, so it can't
    // arrive as the wrapper's SimulationError either, nor can the refusal a
    // sensitivity run reaches mid-run (issue #1279). `bngsim._exceptions`
    // is imported lazily inside the lambda so module construction order
    // remains free of cycles.
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p)
                std::rethrow_exception(p);
        } catch (const bngsim::TimeoutError &e) {
            py::object cls = py::module_::import("bngsim._exceptions").attr("SimulationTimeout");
            py::object exc = cls(py::str(e.what()), py::arg("timeout") = e.timeout_seconds(),
                                 py::arg("elapsed") = e.elapsed_seconds());
            PyErr_SetObject(cls.ptr(), exc.ptr());
        } catch (const bngsim::SparseJacobianUnavailable &e) {
            // A refusal by name (issue #1313): its own type, so a caller need not
            // read the message to tell it from a solver failure.
            py::object cls =
                py::module_::import("bngsim._exceptions").attr("SparseJacobianUnavailableError");
            py::object exc = cls(py::str(e.what()));
            PyErr_SetObject(cls.ptr(), exc.ptr());
        } catch (const bngsim::TraversalLimitRefused &e) {
            // A traversal limit NFsim would run wrong under, refused where the
            // model loads: an argument the call cannot take.
            py::module_ exceptions = py::module_::import("bngsim._exceptions");
            py::dict details;
            details["argument"] = "traversal_limit";
            details["value"] = e.limit();
            details["automatic_limit"] =
                e.automatic_limit() ? py::cast(*e.automatic_limit()) : py::object(py::none());
            py::dict remedy;
            remedy["kind"] = "pass_argument";
            remedy["argument"] = "traversal_limit";
            remedy["value"] = py::none();
            py::list remedies;
            remedies.append(remedy);
            py::object cls = exceptions.attr("UsageError");
            py::object exc = cls(py::str(e.what()), py::arg("code") = "usage.invalid_argument",
                                 py::arg("details") = details, py::arg("remedies") = remedies);
            PyErr_SetObject(cls.ptr(), exc.ptr());
        } catch (const bngsim::TimeSpanOutOfReach &e) {
            // Issue #1838: a span an ODE run cannot step through, an argument
            // the run cannot take, typed as Python's own refusals of a span are.
            // Its own code, since whether a run reaches it can turn on the
            // model's values, which a batch row and a scan point name.
            py::object cls = py::module_::import("bngsim._exceptions").attr("UsageError");
            py::object exc = cls(py::str(e.what()), py::arg("code") = "usage.span_out_of_reach");
            PyErr_SetObject(cls.ptr(), exc.ptr());
        } catch (const bngsim::SensitivityRefusedForParameters &e) {
            // Issue #1435: a refusal mid-run whose condition turns on the
            // requested columns. Caught before its base, which would take it.
            py::object cls = py::module_::import("bngsim._exceptions")
                                 .attr("SensitivityRefusedForParametersError");
            PyErr_SetObject(cls.ptr(), cls(py::str(e.what())).ptr());
        } catch (const bngsim::Chattering &e) {
            // Issue #2057: which switch, when and how many crossings, as data. Caught before its
            // base, which would take it.
            py::object cls = py::module_::import("bngsim._exceptions").attr("SimulationError");
            py::dict details;
            details["slot"] = e.slot();
            details["t"] = e.t();
            details["crossings"] = e.count();
            py::object exc = cls(py::str(e.what()), py::arg("solver_flag") = e.flag_name(),
                                 py::arg("details") = details);
            PyErr_SetObject(cls.ptr(), exc.ptr());
        } catch (const bngsim::SolverFailure &e) {
            // Issue #1702: the flag travels as data, so the code does not hang
            // on the message's wording.
            py::object cls = py::module_::import("bngsim._exceptions").attr("SimulationError");
            py::object exc = cls(py::str(e.what()), py::arg("solver_flag") = e.flag_name());
            PyErr_SetObject(cls.ptr(), exc.ptr());
        } catch (const bngsim::SensitivityUnsupported &e) {
            // Issue #1279: a refusal the solver reaches mid-run is typed as the
            // ones raised before a run are, and is still the SimulationError the
            // refusals thrown as std::runtime_error were.
            py::object cls =
                py::module_::import("bngsim._exceptions").attr("SensitivityRefusedDuringRunError");
            PyErr_SetObject(cls.ptr(), cls(py::str(e.what())).ptr());
        }
    });

    // ─── SolverStats ─────────────────────────────────────────────────────────
    py::class_<bngsim::SolverStats>(m, "SolverStats")
        .def(py::init<>())
        .def_readwrite("n_steps", &bngsim::SolverStats::n_steps)
        .def_readwrite("n_rhs_evals", &bngsim::SolverStats::n_rhs_evals)
        .def_readwrite("n_jac_evals", &bngsim::SolverStats::n_jac_evals)
        .def_readwrite("n_jac_rhs_evals", &bngsim::SolverStats::n_jac_rhs_evals)
        .def_readwrite("n_jac_formations", &bngsim::SolverStats::n_jac_formations)
        .def_readwrite("n_err_test_fails", &bngsim::SolverStats::n_err_test_fails)
        .def_readwrite("n_nonlin_iters", &bngsim::SolverStats::n_nonlin_iters)
        .def_readwrite("n_nonlin_conv_fails", &bngsim::SolverStats::n_nonlin_conv_fails)
        .def_readwrite("n_sens_err_test_fails", &bngsim::SolverStats::n_sens_err_test_fails)
        .def_readwrite("n_sens_nonlin_conv_fails", &bngsim::SolverStats::n_sens_nonlin_conv_fails)
        .def_readwrite("n_roundoff_steps", &bngsim::SolverStats::n_roundoff_steps)
        .def_readwrite("roundoff_first_row", &bngsim::SolverStats::roundoff_first_row)
        .def_readwrite("roundoff_spacing", &bngsim::SolverStats::roundoff_spacing)
        .def_readwrite("linear_solver", &bngsim::SolverStats::linear_solver)
        .def_readwrite("klu_ordering", &bngsim::SolverStats::klu_ordering)
        .def_readwrite("n_dense_blas_factorizations",
                       &bngsim::SolverStats::n_dense_blas_factorizations)
        .def_readwrite("steady_state_reached", &bngsim::SolverStats::steady_state_reached)
        .def_readwrite("steady_state_residual", &bngsim::SolverStats::steady_state_residual)
        .def("__repr__",
             [](const bngsim::SolverStats &s) {
                 std::ostringstream os;
                 os << "SolverStats(n_steps=" << s.n_steps << ", n_rhs_evals=" << s.n_rhs_evals
                    << ", n_jac_evals=" << s.n_jac_evals
                    << ", n_err_test_fails=" << s.n_err_test_fails
                    << ", n_nonlin_iters=" << s.n_nonlin_iters
                    << ", n_nonlin_conv_fails=" << s.n_nonlin_conv_fails << ")";
                 return os.str();
             })
        .def("to_dict", [](const bngsim::SolverStats &s) {
            py::dict d;
            d["n_steps"] = s.n_steps;
            d["n_rhs_evals"] = s.n_rhs_evals;
            d["n_jac_evals"] = s.n_jac_evals;
            d["n_jac_rhs_evals"] = s.n_jac_rhs_evals;
            d["n_jac_formations"] = s.n_jac_formations;
            d["n_err_test_fails"] = s.n_err_test_fails;
            d["n_nonlin_iters"] = s.n_nonlin_iters;
            d["n_nonlin_conv_fails"] = s.n_nonlin_conv_fails;
            d["n_sens_err_test_fails"] = s.n_sens_err_test_fails;
            d["n_sens_nonlin_conv_fails"] = s.n_sens_nonlin_conv_fails;
            d["n_roundoff_steps"] = s.n_roundoff_steps;
            d["roundoff_first_row"] = s.roundoff_first_row;
            d["roundoff_spacing"] = s.roundoff_spacing;
            d["linear_solver"] = s.linear_solver;
            d["klu_ordering"] = s.klu_ordering;
            d["steady_state_reached"] = s.steady_state_reached;
            d["steady_state_residual"] = s.steady_state_residual;
            return d;
        });

    // ─── SsaDiagnostics (GH #110) ──────────────────────────────────────────────
    py::class_<bngsim::SsaDiagnostics>(m, "SsaDiagnostics")
        .def(py::init<>())
        .def_readwrite("n_negative_crossings", &bngsim::SsaDiagnostics::n_negative_crossings)
        .def_readwrite("first_negative_species", &bngsim::SsaDiagnostics::first_negative_species)
        .def_readwrite("n_reverse_fires", &bngsim::SsaDiagnostics::n_reverse_fires)
        .def_readwrite("first_reverse_reaction", &bngsim::SsaDiagnostics::first_reverse_reaction)
        .def_readwrite("n_rounded_populations", &bngsim::SsaDiagnostics::n_rounded_populations)
        .def_readwrite("first_rounded_species", &bngsim::SsaDiagnostics::first_rounded_species)
        .def_readwrite("propensity_backend", &bngsim::SsaDiagnostics::propensity_backend)
        .def_readwrite("ended_by", &bngsim::SsaDiagnostics::ended_by)
        .def_readwrite("n_output_step_rows", &bngsim::SsaDiagnostics::n_output_step_rows)
        // GH #15 — PSA partial-scaling diagnostics.
        .def_readwrite("psa_active", &bngsim::SsaDiagnostics::psa_active)
        .def_readwrite("psa_reaction_index", &bngsim::SsaDiagnostics::psa_reaction_index)
        .def_readwrite("psa_mbar_integral", &bngsim::SsaDiagnostics::psa_mbar_integral)
        .def_readwrite("psa_qexc_integral", &bngsim::SsaDiagnostics::psa_qexc_integral)
        .def_readwrite("psa_time", &bngsim::SsaDiagnostics::psa_time)
        .def_readwrite("psa_exact_event_integral",
                       &bngsim::SsaDiagnostics::psa_exact_event_integral)
        .def_readwrite("psa_scaled_event_integral",
                       &bngsim::SsaDiagnostics::psa_scaled_event_integral)
        .def_readwrite("psa_peak_population", &bngsim::SsaDiagnostics::psa_peak_population)
        .def_readwrite("psa_activation_crossed", &bngsim::SsaDiagnostics::psa_activation_crossed)
        .def("__repr__",
             [](const bngsim::SsaDiagnostics &d) {
                 std::ostringstream os;
                 os << "SsaDiagnostics(n_negative_crossings=" << d.n_negative_crossings
                    << ", first_negative_species='" << d.first_negative_species
                    << "', n_reverse_fires=" << d.n_reverse_fires << ", first_reverse_reaction='"
                    << d.first_reverse_reaction
                    << "', psa_active=" << (d.psa_active ? "True" : "False") << ")";
                 return os.str();
             })
        .def("to_dict", [](const bngsim::SsaDiagnostics &d) {
            py::dict out;
            out["n_negative_crossings"] = d.n_negative_crossings;
            out["first_negative_species"] = d.first_negative_species;
            out["n_reverse_fires"] = d.n_reverse_fires;
            out["first_reverse_reaction"] = d.first_reverse_reaction;
            out["n_rounded_populations"] = d.n_rounded_populations;
            out["first_rounded_species"] = d.first_rounded_species;
            out["propensity_backend"] = d.propensity_backend;
            out["psa_active"] = d.psa_active;
            out["psa_reaction_index"] = d.psa_reaction_index;
            out["psa_mbar_integral"] = d.psa_mbar_integral;
            out["psa_qexc_integral"] = d.psa_qexc_integral;
            out["psa_time"] = d.psa_time;
            out["psa_exact_event_integral"] = d.psa_exact_event_integral;
            out["psa_scaled_event_integral"] = d.psa_scaled_event_integral;
            out["psa_peak_population"] = d.psa_peak_population;
            out["psa_activation_crossed"] = d.psa_activation_crossed;
            return out;
        });

    // ─── SolverOptions ───────────────────────────────────────────────────────
    py::class_<bngsim::SolverOptions>(m, "SolverOptions")
        .def(py::init<>())
        .def_readwrite("rtol", &bngsim::SolverOptions::rtol)
        .def_readwrite("atol", &bngsim::SolverOptions::atol)
        // Issue #196 — per-species absolute tolerance. Empty (the default)
        // leaves the run on the scalar `atol` above and CVodeSStolerances;
        // n_species entries route it to CVodeSVtolerances instead.
        .def_readwrite("atol_vec", &bngsim::SolverOptions::atol_vec)
        // Issue #213 — decades below `atol_vec` that a species keeps being
        // resolved relatively. 0 (the default) is off; > 0 routes the state
        // solve to CVodeWFtolerances and needs a strictly positive atol_vec.
        .def_readwrite("atol_track_decades", &bngsim::SolverOptions::atol_track_decades)
        .def_readwrite("max_steps", &bngsim::SolverOptions::max_steps)
        .def_readwrite("max_step_size", &bngsim::SolverOptions::max_step_size)
        .def_readwrite("jacobian", &bngsim::SolverOptions::jacobian)
        .def_readwrite("force_dense_linear_solver",
                       &bngsim::SolverOptions::force_dense_linear_solver)
        .def_readwrite("force_sparse_linear_solver",
                       &bngsim::SolverOptions::force_sparse_linear_solver)
        .def_readwrite("klu_ordering", &bngsim::SolverOptions::klu_ordering)
        .def_readwrite("continues_trajectory", &bngsim::SolverOptions::continues_trajectory)
        .def_readwrite("quiet_solver_errors", &bngsim::SolverOptions::quiet_solver_errors)
        .def_readwrite("record_observables", &bngsim::SolverOptions::record_observables)
        .def_readwrite("record_functions", &bngsim::SolverOptions::record_functions)
        .def_readwrite("output_sens_observables", &bngsim::SolverOptions::output_sens_observables)
        .def_readwrite("output_sens_functions", &bngsim::SolverOptions::output_sens_functions)
        .def_readwrite("codegen_so_path", &bngsim::SolverOptions::codegen_so_path)
        .def_readwrite("codegen_c_source", &bngsim::SolverOptions::codegen_c_source)
        .def_readwrite("timeout_seconds", &bngsim::SolverOptions::timeout_seconds)
        .def_readwrite("steady_state", &bngsim::SolverOptions::steady_state)
        .def_readwrite("steady_state_tol", &bngsim::SolverOptions::steady_state_tol)
        .def_readwrite("carry_sensitivities", &bngsim::SolverOptions::carry_sensitivities)
        .def_readwrite("event_seed", &bngsim::SolverOptions::event_seed)
        .def(
            "set_stop_check",
            [](bngsim::SolverOptions &self, py::object fn, std::vector<int> species_columns,
               std::vector<int> observable_columns) {
                self.stop_check = make_stop_check(std::move(fn), std::move(species_columns),
                                                  std::move(observable_columns));
            },
            py::arg("fn"), py::arg("species_columns"), py::arg("observable_columns"),
            "Issue #2018: fn(row, t, state, observables, at_root) -> bool, asked at each row "
            "the run records, and at each stop root, with copies of the state entries and "
            "observables at the columns named. True ends the run on that row. None clears it.")
        .def_property_readonly(
            "has_stop_check",
            [](const bngsim::SolverOptions &self) { return static_cast<bool>(self.stop_check); },
            "Whether the run asks a stop check (set_stop_check).")
        .def(
            "set_stop_roots",
            [](bngsim::SolverOptions &self, const std::vector<StopRootSpec> &roots) {
                self.stop_roots = stop_roots_from(roots);
            },
            py::arg("roots"),
            "Issue #2018: the stop conditions' root functions, each (program, side, holds): the "
            "program a list of (kind, index, value) operations on a stack "
            "(bngsim._stop_in_run), the side (+1, -1 or 0) a value of exactly 0 reads as, and "
            "the sign (+1 or -1) of a value the condition holds at. CVODE finds where each "
            "changes sign, and the held loop asks along its steps where one has that sign; the "
            "stop check decides there. Needs a stop check.")
        .def(
            "set_crossing_stops",
            [](bngsim::SolverOptions &self,
               const std::vector<std::tuple<double, int, double>> &stops,
               const std::vector<bool> &restarts) {
                if (!restarts.empty() && restarts.size() != stops.size()) {
                    throw std::invalid_argument("set_crossing_stops: restarts has " +
                                                std::to_string(restarts.size()) + " entries for " +
                                                std::to_string(stops.size()) + " stops");
                }
                std::vector<bngsim::CrossingStop> out;
                out.reserve(stops.size());
                for (size_t i = 0; i < stops.size(); ++i) {
                    const auto &s = stops[i];
                    bngsim::CrossingStop c;
                    c.t_star = std::get<0>(s);
                    c.clock_species_idx0 = std::get<1>(s);
                    c.threshold = std::get<2>(s);
                    c.restart = restarts.empty() || restarts[i];
                    out.push_back(c);
                }
                std::sort(
                    out.begin(), out.end(),
                    [](const bngsim::CrossingStop &a, const bngsim::CrossingStop &b) {
                        return a.t_star < b.t_star;
                    });
                self.crossing_stops = std::move(out);
                // The probes belong to a set of stops. A caller that sets only
                // these has none.
                self.crossing_probes.clear();
            },
            py::arg("stops"), py::arg("restarts") = std::vector<bool>{},
            "Set the model times a fixed time-dependent `piecewise`/`if()` "
            "branch flips at, so the integrator lands ON each crossing instead "
            "of trying to step over it (issue #305). A GH #72 discontinuity "
            "root cannot do this by itself: CVODE tests for a root only on a "
            "step it ACCEPTS, and where the jump is large enough that the error "
            "test rejects every step containing the crossing, t creeps to the "
            "last double below it and wedges at t + h == t without the root "
            "ever firing. Each entry is (time, clock_species_index, threshold); "
            "the clock index is -1 for a condition on literal simulation time, "
            "and otherwise names the counter species the condition thresholds, "
            "which run() lands on `threshold` at the stop so the restart reads "
            "the after-branch (issue #443). `restarts`, one bool per stop when "
            "given, says whether the integrator is restarted there (the default) "
            "or only made to end a step on it, for a time the right-hand side "
            "bends at without jumping (issue #709). Resolved by bngsim."
            "_switch_sensitivity.fixed_crossing_stops; empty (the default) "
            "leaves the integration loop untouched.")
        .def(
            "set_crossing_probes",
            [](bngsim::SolverOptions &self,
               const std::vector<std::tuple<double, int, double>> &stops) {
                std::vector<bngsim::CrossingStop> out;
                out.reserve(stops.size());
                for (const auto &s : stops) {
                    bngsim::CrossingStop c;
                    c.t_star = std::get<0>(s);
                    c.clock_species_idx0 = std::get<1>(s);
                    c.threshold = std::get<2>(s);
                    out.push_back(c);
                }
                std::stable_sort(
                    out.begin(), out.end(),
                    [](const bngsim::CrossingStop &a, const bngsim::CrossingStop &b) {
                        return a.t_star < b.t_star;
                    });
                self.crossing_probes = std::move(out);
            },
            py::arg("stops"),
            "Set every fixed crossing of the run, one entry per (time, "
            "clock_species_index, threshold), without the merge that leaves "
            "set_crossing_stops one stop per instant. Stepping does not read "
            "it. The event sensitivity jump asks each fixed switch on an "
            "event's instant for its own jump (issue #767), and two "
            "conditions that cross together are two switches. Resolved by "
            "bngsim._switch_sensitivity.all_fixed_crossings.")
        // Forward sensitivity options
        .def(
            "set_sensitivity_params",
            [](bngsim::SolverOptions &self, std::vector<std::string> params) {
                self.sensitivity.param_names = std::move(params);
            },
            py::arg("params"), "Set parameter names for forward sensitivity analysis")
        .def(
            "set_sensitivity_ic",
            [](bngsim::SolverOptions &self, std::vector<std::string> species) {
                self.sensitivity.ic_species_names = std::move(species);
            },
            py::arg("species"),
            "Set species names for forward initial-condition sensitivity. "
            "Each named species's IC contributes a sensitivity column "
            "dY(t)/dY_k(0); the variational ODE has zero source term and "
            "is integrated by the codegen sens RHS, so codegen must be "
            "enabled for IC-sens workflows.")
        .def(
            "set_sensitivity_method",
            [](bngsim::SolverOptions &self, const std::string &method) {
                self.sensitivity.method = method;
            },
            py::arg("method"),
            "Set the CVODES corrector strategy for the coupled state + "
            "sensitivity ODE system. Both modes integrate state and all "
            "sensitivity equations as one extended ODE in a single "
            "CVODES pass; they differ only in how each step's nonlinear "
            "solve is structured.\n\n"
            "  'staggered' (default, CV_STAGGERED): state first, then "
            "sensitivities as a separate solve. Two smaller nonlinear "
            "solves per step. Often more robust for stiff or large "
            "systems; CVODES' default.\n"
            "  'simultaneous' (CV_SIMULTANEOUS): state and all "
            "sensitivities solved together as one coupled nonlinear "
            "system at every step. Often a touch faster per step on "
            "small / well-conditioned problems. AMICI's default.")
        .def(
            "set_ic_param_sens",
            [](bngsim::SolverOptions &self,
               const std::vector<std::tuple<int, int, double>> &triples) {
                self.sensitivity.ic_param_sens.clear();
                self.sensitivity.ic_param_sens.reserve(triples.size());
                for (const auto &t : triples) {
                    self.sensitivity.ic_param_sens.push_back(
                        {std::get<0>(t), std::get<1>(t), std::get<2>(t)});
                }
            },
            py::arg("triples"),
            "Set the initial-condition sensitivity seeds ∂x_i(0)/∂p as "
            "(species_idx0, primary_param_idx0, ∂IC/∂primary) triples (issue "
            "#43). Computed by the Python codegen layer via the sympy "
            "derived-parameter chain rule so a species IC named by a derived "
            "(ConstantExpression) parameter — e.g. Rtot = R0 — seeds the "
            "forward sensitivity w.r.t. the underlying primary. When set, these "
            "replace the model's species_ic_param_refs() identity seeding "
            "entirely (they already cover direct-parameter ICs with "
            "coefficient 1).")
        .def(
            "set_switch_time_sens",
            [](bngsim::SolverOptions &self,
               const std::vector<std::tuple<double, int, double, std::vector<double>,
                                            std::vector<int>, std::vector<double>, bool,
                                            std::vector<std::pair<int, double>>,
                                            std::vector<std::pair<int, double>>, int>>
                   &records) {
                self.sensitivity.switch_times.clear();
                self.sensitivity.switch_times.reserve(records.size());
                for (const auto &r : records) {
                    bngsim::SwitchTimeSens sw;
                    sw.t_star = std::get<0>(r);
                    sw.clock_species_idx0 = std::get<1>(r);
                    sw.threshold = std::get<2>(r);
                    sw.dtstar_dp = std::get<3>(r);
                    sw.isolate_param_idx0 = std::get<4>(r);
                    sw.isolate_delta = std::get<5>(r);
                    sw.fixed_on_instant = std::get<6>(r);
                    sw.instant_clocks = std::get<7>(r);
                    sw.instant_other_clocks = std::get<8>(r);
                    sw.instant_role = std::get<9>(r);
                    if (sw.isolate_param_idx0.size() != sw.isolate_delta.size()) {
                        throw std::invalid_argument(
                            "set_switch_time_sens: isolate_param_idx0 and isolate_delta must be "
                            "the same length");
                    }
                    self.sensitivity.switch_times.push_back(std::move(sw));
                }
                std::stable_sort(
                    self.sensitivity.switch_times.begin(), self.sensitivity.switch_times.end(),
                    [](const bngsim::SwitchTimeSens &a, const bngsim::SwitchTimeSens &b) {
                        return a.t_star < b.t_star;
                    });
            },
            py::arg("records"),
            "Set the switch-time crossings to stop at and jump across, as "
            "(t_star, clock_species_idx0, threshold, [∂t*/∂p per param column], "
            "[isolate_param_idx0], [isolate_delta], fixed_on_instant, [instant_clocks], "
            "[instant_other_clocks], instant_role) "
            "records (issue #48). A "
            "switch time is a fitted parameter that sets "
            "WHEN a step in the dynamics occurs — an `if(t>=sigma, ...)` onset "
            "time. Its whole gradient is the jump s⁺ = s⁻ + (f⁻−f⁺)·∂t*/∂p at "
            "the crossing, since ∂f/∂p is a clean 0 inside each smooth branch. "
            "clock_species_idx0 is the unit-rate counter species whose crossing "
            "of `threshold` flips the branch (-1 for literal simulation time). "
            "isolate_param_idx0/isolate_delta are the parameter bumps applied "
            "only while f⁻ is read, so that a crossing sharing its instant with "
            "another falls back to its before-branch alone and is charged only "
            "its own jump (issue #375); both empty — every model with distinct "
            "switch times — reads the plain f⁻ − f⁺. fixed_on_instant says a "
            "crossing no requested column moves shares this one's clock and "
            "instant (issue #767). instant_clocks lists the other crossings on "
            "this instant that a rate law reads together with this one, as "
            "(clock_species_idx0, value) pairs, -1 for the time (issue #951), "
            "and instant_other_clocks every crossing on the instant that is on "
            "another clock. instant_role is bits: 1, the crossing is read as "
            "coming after the one it shares its instant with, and where a rate "
            "law composes the two its column is a one-sided derivative, reported "
            "in ResultCore.one_sided_switches; 2, it is isolated beside a "
            "crossing with no parameter of its own, and its ∂t*/∂p here is its "
            "own less that one's; 4, it is that crossing, emitted with the "
            "instant's merged jump (issue #1822). Detection and the chain "
            "rule to fitted primaries are done by bngsim._switch_sensitivity; "
            "empty records (the default) leave the integration loop untouched.")
        .def(
            "set_event_time_sens",
            [](bngsim::SolverOptions &self,
               const std::vector<std::pair<int, std::vector<double>>> &records) {
                self.sensitivity.event_times.clear();
                self.sensitivity.event_times.reserve(records.size());
                for (const auto &r : records) {
                    bngsim::EventTimeSens et;
                    et.event_idx0 = r.first;
                    et.dtstar_dp = r.second;
                    self.sensitivity.event_times.push_back(std::move(et));
                }
            },
            py::arg("records"),
            "Set the event-time sensitivities ∂t*/∂p as (event_idx0, [∂t*/∂p "
            "per param column]) records (issue #49). An event whose trigger "
            "thresholds a fitted constant — `time >= T0` with T0 requested — "
            "fires at a time that moves with the parameter, so its "
            "forward-sensitivity jump carries two extra terms beyond the GH "
            "#212 state jump: s⁺ = ∂h/∂x·(s⁻ + f⁻·∂t*/∂p) + ∂h/∂p − f⁺·∂t*/∂p. "
            "Detection and the chain rule to fitted primaries are done by "
            "bngsim._switch_sensitivity; empty (the default) collapses the jump "
            "to the GH #212 form — except for a state-dependent trigger, whose "
            "∂t*/∂p the solver differentiates at the fire instead (issue #144).")
        .def(
            "set_stall_watch_conditions",
            [](bngsim::SolverOptions &self, const std::vector<std::string> &conditions) {
                self.sensitivity.stall_watch_conditions = conditions;
            },
            py::arg("conditions"),
            "Issue #959: conditions over model state, as source text, that a run "
            "without sensitivities watches for a state pinned on their surface "
            "(issue #928) and puts across, without registering them as roots. For "
            "thresholds rooted another way, an SBML model's discontinuity triggers.")
        .def(
            "set_state_switch_reactions",
            [](bngsim::SolverOptions &self, const std::vector<std::vector<int>> &reactions) {
                self.sensitivity.state_switch_reactions = reactions;
            },
            py::arg("reactions"),
            "Parallel to set_state_switch_conditions: the 0-based reactions whose "
            "rate law reads each condition. The sensitivity jump reads what a "
            "crossing changes from these reactions' flux alone, so no other species "
            "can hide or fake a jump (issue #763). A condition with no entry is "
            "judged over the whole right-hand side, as before; an empty entry means "
            "no listed rate law reads it, so the crossing is continuous. A jump the "
            "listed reactions do not account for is judged as before.")
        .def(
            "set_held_equality_conditions",
            [](bngsim::SolverOptions &self, const std::vector<std::string> &conditions) {
                self.sensitivity.held_equality_conditions = conditions;
            },
            py::arg("conditions"),
            "Issue #1279: rate-law equalities over model state, as source text "
            "(`Bobs==0`), that a sensitivity run roots where the state leaves their "
            "surface. The run is refused there with SensitivityUnsupportedError "
            "where the rate laws reading one change and no jump at that instant "
            "covers it (issue #1228). Empty (the default) watches none.")
        .def(
            "set_held_equality_reactions",
            [](bngsim::SolverOptions &self, const std::vector<std::vector<int>> &reactions) {
                self.sensitivity.held_equality_reactions = reactions;
            },
            py::arg("reactions"),
            "Parallel to set_held_equality_conditions (issue #1279): the 0-based "
            "reactions whose rate law reads each equality.")
        .def(
            "set_held_equality_inner",
            [](bngsim::SolverOptions &self, const std::vector<std::vector<std::string>> &inner) {
                self.sensitivity.held_equality_inner = inner;
            },
            py::arg("inner"),
            "Parallel to set_held_equality_conditions (issue #1279): the state-switch "
            "conditions written inside each equality, whose crossing covers a leaving "
            "at the same instant.")
        .def(
            "set_state_switch_guards",
            [](bngsim::SolverOptions &self, const std::vector<std::string> &guards) {
                self.sensitivity.state_switch_guards = guards;
            },
            py::arg("guards"),
            "Parallel to set_state_switch_conditions (issue #1147): for each, the "
            "if() branches its step or bend calls switch a rate law in, as an "
            "expression that reads 1 where one of them is on, or an empty string "
            "where one of its readings stands in no branch. A plain run steps on "
            "through a crossing whose every branch is off rather than restart.")
        .def(
            "set_state_switch_conditions",
            [](bngsim::SolverOptions &self, const std::vector<std::string> &conditions) {
                self.sensitivity.state_switch_conditions = conditions;
            },
            py::arg("conditions"),
            "Set the rate-law conditions that read model state, as source text — "
            "one relational atom per entry, `Virus<1` (issue #150). Such a "
            "condition flips a branch of f at a crossing whose time moves with "
            "every parameter through the trajectory, so dx/dθ is DISCONTINUOUS "
            "there by the saltation term (f⁻−f⁺)·dt*/dθ — a term neither the "
            "analytic sensitivity RHS nor CVODES' difference quotient carries. "
            "run() resolves each through NetworkModel.state_switch_residual, "
            "registers that residual as a CVODE root so the crossing is located, "
            "and applies the jump there. A run without sensitivities roots the "
            "residuals it is given and applies no jump; it restarts at a crossing "
            "only where the flow clearly carries the state across (issue #897). "
            "Empty (the default) leaves the root set untouched.")
        .def(
            "set_switch_pinned_params",
            [](bngsim::SolverOptions &self, const std::vector<int> &param_idx0) {
                self.sensitivity.switch_pinned_params = param_idx0;
            },
            py::arg("param_idx0"),
            "Hold these parameters (0-based indices) at their nominal value "
            "against CVODES' internal finite-difference sensitivity probe "
            "(issue #48). A switch-time parameter enters the RHS only through an "
            "`if()` condition, so ∂f/∂p is 0 in every branch interior — but an FD "
            "probe of it MOVES the switch, dragging the kink into the approach to "
            "the crossing and stalling the solver at mxstep. Pinning returns the "
            "correct (zero) source term and leaves the switch where the model puts "
            "it. Set only for parameters bngsim._switch_sensitivity has verified "
            "appear solely in conditions.")
        .def(
            "set_sensitivity_error_control",
            [](bngsim::SolverOptions &self, bool val) { self.sensitivity.error_control = val; },
            py::arg("error_control"), "Include sensitivities in error test (default: true)")
        // JAX AD Jacobian callback.
        // The Python callable takes (t, y_array, param_array) and returns
        // a flat column-major Jacobian array. The C++ wrapper bridges this
        // to the std::function<void(double, const double*, double*, int)>
        // expected by CvodeSimulator, handling GIL acquisition.
        .def(
            "set_jax_jac_fn",
            [](bngsim::SolverOptions &self, py::object py_fn) {
                if (py_fn.is_none()) {
                    self.jax_jac_fn = nullptr;
                    return;
                }
                // Capture the Python callable. The C++ callback will acquire the
                // GIL before calling into Python (CVODE releases GIL during run).
                self.jax_jac_fn = [py_fn](double t, const double *y_ptr, double *jac_ptr, int ns) {
                    // Acquire GIL to call Python
                    py::gil_scoped_acquire acquire;

                    // The state handed to the callback is a COPY (GH #576).
                    //
                    // This used to be a zero-copy view over CVODE's N_Vector
                    // storage with `py::cast(0)` as its base — an integer, which
                    // owns nothing and keeps nothing alive. Two ways that bit:
                    //
                    //  * a callback that retained the array (a trace, a debug
                    //    log, a closure over it) held a numpy array pointing
                    //    into memory CVODE frees at teardown. Reading it
                    //    afterwards returned whatever had since been allocated
                    //    there — plausible-looking floats, never an error;
                    //  * the view was WRITEABLE over a `const double *`. A
                    //    callback assigning into its argument wrote into
                    //    CVODE's own vector — which did not move the
                    //    trajectory in the cases probed here, since CVODE does
                    //    not read that vector again after the Jacobian call,
                    //    but is a const the binding had no business casting
                    //    away and nothing documents as safe.
                    //
                    // A copy of ns doubles ends both, and costs nothing next to
                    // the Jacobian evaluation it precedes — the callback is
                    // about to do ns² work, and a JAX-traced one allocates far
                    // more than this on its own. The copy is a genuine array:
                    // it outlives the run, and writing into it is a caller's
                    // business rather than a corrupted integrator.
                    auto y_arr = py::array_t<double>(static_cast<py::ssize_t>(ns), y_ptr);

                    // Call Python: fn(t, y_array) -> flat column-major jac array
                    py::object result = py_fn(t, y_arr);

                    // Copy result into CVODE's Jacobian buffer.
                    //
                    // GH #566 — this used to cast to a bare py::array_t<double> and
                    // memcpy ns*ns doubles out of it with nothing checking that it
                    // held that many. A callback returning a shorter array (a stub,
                    // a partially built matrix, a model whose species count moved)
                    // read foreign heap past its end straight into CVODE's Newton
                    // matrix. The corruption does not announce itself: it surfaces
                    // as a convergence failure, or as non-finite concentrations from
                    // an integration that looked ordinary, with nothing pointing at
                    // the callback. Two smaller hazards sat beside it — a
                    // non-contiguous array made the copy read the wrong strides (a
                    // wrong dtype did not: array_t's default flags already carry
                    // forcecast), and `ns * ns` was computed in `int`, which
                    // overflows above ns = 46340 before it widens to size_t.
                    //
                    // f_style|forcecast converts a strided or wrong-dtype result
                    // into a Fortran-ordered float64 temporary. A flat array is the
                    // same either way; an (ns, ns) matrix J[i, j] = df_i/dy_j lands
                    // in exactly the column-major layout CVODE's dense matrix holds.
                    // c_style would hand CVODE that matrix's transpose, and quietly:
                    // Newton tolerates an inexact Jacobian, so the run still ends,
                    // just on the wrong matrix. The size check is then the only
                    // thing left, and it is done in size_t.
                    auto jac_arr =
                        result
                            .cast<py::array_t<double, py::array::f_style | py::array::forcecast>>();
                    const size_t want = static_cast<size_t>(ns) * static_cast<size_t>(ns);
                    const size_t got = static_cast<size_t>(jac_arr.size());
                    if (got != want) {
                        throw py::value_error(
                            "JAX Jacobian callback returned " + std::to_string(got) +
                            " element(s); this model has " + std::to_string(ns) +
                            " species, so a dense Jacobian is " + std::to_string(ns) + "x" +
                            std::to_string(ns) + " = " + std::to_string(want) +
                            " elements (a flat column-major array, or a " + std::to_string(ns) +
                            "x" + std::to_string(ns) + " matrix whose [i, j] is df_i/dy_j).");
                    }
                    auto buf = jac_arr.request();
                    const double *src = static_cast<const double *>(buf.ptr);
                    std::memcpy(jac_ptr, src, want * sizeof(double));
                };
            },
            py::arg("fn"),
            "Set JAX AD Jacobian callback. fn(t, y_array) -> flat_jac_array (col-major)");

    // ─── TimeSpec ────────────────────────────────────────────────────────────
    py::class_<bngsim::TimeSpec>(m, "TimeSpec")
        .def(py::init<>())
        .def_readwrite("t_start", &bngsim::TimeSpec::t_start)
        .def_readwrite("t_end", &bngsim::TimeSpec::t_end)
        .def_readwrite("n_points", &bngsim::TimeSpec::n_points)
        .def_readwrite("sample_times", &bngsim::TimeSpec::sample_times);
    // Issue #2060: the times of a run far from t = 0 on its own clock, with where that clock
    // starts, for the plan of a held run; None for a run that is not moved.
    m.def(
        "_on_own_clock",
        [](const bngsim::TimeSpec &times) -> py::object {
            if (bngsim::ode_elapsed_clock_origin(times) == 0.0)
                return py::none();
            bngsim::TimeSpec own = times;
            const double origin = bngsim::moved_back(0.0, bngsim::onto_own_clock(own));
            return py::make_tuple(own, origin);
        },
        py::arg("times"));
    m.def("_on_the_runs_clock", &bngsim::on_the_runs_clock, py::arg("message"), py::arg("origin"));

    // ─── Result ──────────────────────────────────────────────────────────────
    //
    // Wraps bngsim::Result. Data is converted to NumPy arrays on access.
    // The arrays own copies of the data (via capsule), so the C++ Result
    // can be freed after the Python Result is constructed.
    py::class_<bngsim::Result>(m, "ResultCore")
        .def(py::init<>())
        .def_property_readonly("n_times", &bngsim::Result::n_times)
        // n_species/species_{data,names} project to the reported species subset
        // (GH #71). reported_species_indices() is empty for every all-reported
        // model — the trivial path returns the full set, byte-identical. Only an
        // SBML model with an event-mutated parameter/compartment promoted to a
        // species carries a non-empty projection; those columns are full
        // integrator state but not floating-species trajectory output.
        .def_property_readonly("n_species",
                               [](const bngsim::Result &r) {
                                   const auto &keep = r.reported_species_indices();
                                   return keep.empty() ? r.n_species()
                                                       : static_cast<int>(keep.size());
                               })
        // observable_{names,data,n_observables} drop the loader's internal
        // network-rewrite scaffolding observables (`__bngsim_net_rewrite_obs_*`,
        // issue #61). These back the rewritten legacy Sat/Hill functional rate
        // laws inside the model but are not user observables and must not leak
        // into the .gdat surface or the public API. Mirrors the _rateLawN
        // function filtering above.
        .def_property_readonly(
            "n_observables",
            [](const bngsim::Result &r) {
                return static_cast<int>(
                    bngsim::public_observable_indices(r.observable_names()).size());
            })
        .def_property_readonly("time",
                               [](const bngsim::Result &r) { return vec_to_ndarray_1d(r.time()); })
        .def_property_readonly("species_data",
                               [](const bngsim::Result &r) {
                                   const auto &keep = r.reported_species_indices();
                                   const int n_t = r.n_times();
                                   const int n_raw = r.n_species();
                                   if (keep.empty()) {
                                       return vec_to_ndarray_2d(r.species_data(), n_t, n_raw);
                                   }
                                   return kept_columns_to_ndarray_2d(r.species_data(), n_t, n_raw,
                                                                     keep);
                               })
        .def_property_readonly("observable_data",
                               [](const bngsim::Result &r) {
                                   return kept_columns_to_ndarray_2d(
                                       r.observable_data(), r.n_times(), r.n_observables(),
                                       bngsim::public_observable_indices(r.observable_names()));
                               })
        .def_property_readonly("species_names",
                               [](const bngsim::Result &r) -> std::vector<std::string> {
                                   const auto &keep = r.reported_species_indices();
                                   const auto &raw = r.species_names();
                                   if (keep.empty()) {
                                       return raw;
                                   }
                                   std::vector<std::string> out;
                                   out.reserve(keep.size());
                                   for (size_t i : keep) {
                                       out.push_back(raw[i]);
                                   }
                                   return out;
                               })
        // The FULL integrator state (issue #508): every core state entry, the
        // event-promoted parameters and compartments the species projection
        // above hides included, exactly as the integrator held it and in
        // NetworkModel::species_names order — the rows Model.rhs / jacobian
        // take. Byte-identical to species_data / species_names when the
        // projection is empty.
        .def_property_readonly("state_data",
                               [](const bngsim::Result &r) {
                                   return vec_to_ndarray_2d(r.species_data(), r.n_times(),
                                                            r.n_species());
                               })
        .def_property_readonly("state_names",
                               [](const bngsim::Result &r) { return r.species_names(); })
        .def_property_readonly("observable_names",
                               [](const bngsim::Result &r) {
                                   const auto &raw = r.observable_names();
                                   std::vector<std::string> out;
                                   for (size_t i : bngsim::public_observable_indices(raw)) {
                                       out.push_back(raw[i]);
                                   }
                                   return out;
                               })
        // expression_{data,names,n_expressions} drop the auto-generated
        // _rateLawN rate-law functions that BNG2.pl synthesises for
        // run_network/NFsim but filters out of its .gdat/.scan output. Names
        // stay bare here: downstream consumers use them as in-memory column
        // keys (constraint/experimental-data matching expects the bare name,
        // matching how a BNG2.pl .gdat is read back with the "()" stripped).
        // The BNG2.pl "()" header convention is a file-write concern applied
        // at serialization, not here. Unfiltered values: raw_expression_*.
        .def_property_readonly("expression_data",
                               [](const bngsim::Result &r) {
                                   return kept_columns_to_ndarray_2d(
                                       r.expression_data(), r.n_times(), r.n_expressions(),
                                       user_function_indices(r.expression_names()));
                               })
        .def_property_readonly("expression_names",
                               [](const bngsim::Result &r) {
                                   const auto &raw = r.expression_names();
                                   std::vector<std::string> out;
                                   for (size_t i : user_function_indices(raw)) {
                                       out.push_back(raw[i]);
                                   }
                                   return out;
                               })
        .def_property_readonly("n_expressions",
                               [](const bngsim::Result &r) {
                                   return static_cast<int>(
                                       user_function_indices(r.expression_names()).size());
                               })
        // .gdat/.scan function-column header labels. Since bngsim emits bare
        // headers (no "()", issue #58), these are identical to expression_names;
        // the property is retained for consumers that assemble file headers
        // (e.g. a consumer-built .scan) and want an intent-revealing name.
        .def_property_readonly("gdat_expression_names",
                               [](const bngsim::Result &r) {
                                   const auto &raw = r.expression_names();
                                   std::vector<std::string> out;
                                   for (size_t i : user_function_indices(raw)) {
                                       out.push_back(raw[i]);
                                   }
                                   return out;
                               })
        // Unfiltered function columns (includes internal _rateLawN, bare names).
        // For debugging internal rate-law values; not part of BNG2.pl output.
        .def_property_readonly("raw_expression_data",
                               [](const bngsim::Result &r) {
                                   return vec_to_ndarray_2d(r.expression_data(), r.n_times(),
                                                            r.n_expressions());
                               })
        .def_property_readonly("raw_expression_names", &bngsim::Result::expression_names)
        .def_property_readonly("raw_n_expressions", &bngsim::Result::n_expressions)
        .def_property_readonly(
            "solver_stats",
            [](const bngsim::Result &r) -> const bngsim::SolverStats & { return r.solver_stats(); },
            py::return_value_policy::reference_internal)
        .def_property_readonly(
            "ssa_diagnostics",
            [](const bngsim::Result &r) -> const bngsim::SsaDiagnostics & {
                return r.ssa_diagnostics();
            },
            py::return_value_policy::reference_internal)
        .def("to_gdat", &bngsim::Result::to_gdat, py::arg("path"),
             py::arg("print_functions") = false, py::arg("print_rate_laws") = false,
             "Export observables in BNG .gdat format. Function headers are bare "
             "(no '()') and identical across methods. With print_functions=True, "
             "append user-named function columns; with print_rate_laws=True, also "
             "append the auto-generated _rateLawN columns (still bare).")
        .def("to_cdat", &bngsim::Result::to_cdat, py::arg("path"),
             "Export species in BNG .cdat format")
        .def("keep_rows", &bngsim::Result::keep_rows, py::arg("begin"), py::arg("end"),
             "Keep only rows [begin, end) of every recorded block, in place (issue #2012): "
             "the rows a run walked to integrate its whole interval and was not asked to "
             "report.")
        .def("drop_outputs", &bngsim::Result::drop_outputs,
             "Drop the observables and the functions, with their names and output "
             "sensitivities, in place (issue #2164): a run asked for its species alone, "
             "run(record='species'), keeps the time, the species and their sensitivities.")
        .def("_take_sensitivity_block", &take_sensitivity_block, py::arg("name"),
             "The sensitivity block the property `name` copies, moved out of this result "
             "(issue #2553): the property raises from then on. Internal.")
        // Sensitivity data (CVODES forward sensitivities)
        .def_property_readonly("n_sens_params", &bngsim::Result::n_sens_params)
        .def_property_readonly("sens_param_names", &bngsim::Result::sens_param_names)
        .def_property_readonly(
            "one_sided_switches",
            [](const bngsim::Result &r) {
                std::vector<std::tuple<double, std::vector<int>, std::vector<int>>> out;
                for (const auto &e : r.one_sided_switches()) {
                    out.emplace_back(e.t, e.columns, e.directions);
                }
                return out;
            },
            "Switch times whose columns are one-sided derivatives, as (t, [param "
            "column], [direction]) with direction +1 for the parameter increased "
            "and -1 for it decreased (issue #1822).")
        .def_property_readonly(
            "sensitivity_data",
            [](const bngsim::Result &r) {
                // Return as 3D array: (n_times, n_species, n_sens_params).
                //
                // The species (row) axis is projected to the reported subset, the
                // same rule species_data/species_names/n_species follow above (GH
                // #71/#202) — one species axis on the Python surface, so a
                // dL/dY built from ``result.species`` contracts against this
                // tensor row-for-row (Result.gradient and friends). Empty
                // projection ⇒ the full block, byte-identical. The derivative of
                // a promoted (event-target) symbol stays reachable: the loader
                // gives every one of them a same-named observable, so it is
                // ``output_sensitivities("observable:<name>")``.
                int nt = r.n_times();
                int ns = r.n_species();
                int np = r.n_sens_params();
                if (np == 0 || r.sensitivity_data().empty()) {
                    return py::array_t<double>({0, 0, 0});
                }
                const auto &keep = r.reported_species_indices();
                if (!keep.empty()) {
                    return sens_block_to_ndarray_3d_rows(r.sensitivity_data(), nt, np, keep);
                }
                auto *vec = new std::vector<double>(r.sensitivity_data());
                auto capsule =
                    py::capsule(vec, [](void *p) { delete static_cast<std::vector<double> *>(p); });
                return py::array_t<double>(
                    {nt, ns, np},
                    {static_cast<py::ssize_t>(static_cast<size_t>(ns) * np * sizeof(double)),
                     static_cast<py::ssize_t>(np * sizeof(double)),
                     static_cast<py::ssize_t>(sizeof(double))},
                    vec->data(), capsule);
            })
        // GH #616 — SSA per-reaction event statistics, (n_times, n_reactions);
        // (n_times, 0) unless the run recorded them (set_record_reaction_stats).
        .def_property_readonly("n_reaction_stats", &bngsim::Result::n_reaction_stats)
        .def_property_readonly("reaction_labels", &bngsim::Result::reaction_labels)
        .def_property_readonly("reaction_firing_counts",
                               [](const bngsim::Result &r) {
                                   return vec_to_ndarray_2d(r.reaction_firing_counts(), r.n_times(),
                                                            r.n_reaction_stats());
                               })
        .def_property_readonly("reaction_propensity_integrals",
                               [](const bngsim::Result &r) {
                                   return vec_to_ndarray_2d(r.reaction_propensity_integrals(),
                                                            r.n_times(), r.n_reaction_stats());
                               })
        // IC sensitivity data
        .def_property_readonly("n_sens_ic_species", &bngsim::Result::n_sens_ic_species)
        .def_property_readonly("sens_ic_species_names", &bngsim::Result::sens_ic_species_names)
        .def_property_readonly(
            "sensitivity_ic_data",
            [](const bngsim::Result &r) {
                // Row axis projected exactly like ``sensitivity_data`` above; the
                // *column* axis is sens_ic_species_names(), an explicitly named
                // request, and is left alone.
                int nt = r.n_times();
                int ns = r.n_species();
                int nic = r.n_sens_ic_species();
                if (nic == 0 || r.sensitivity_ic_data().empty()) {
                    return py::array_t<double>({0, 0, 0});
                }
                const auto &keep = r.reported_species_indices();
                if (!keep.empty()) {
                    return sens_block_to_ndarray_3d_rows(r.sensitivity_ic_data(), nt, nic, keep);
                }
                auto *vec = new std::vector<double>(r.sensitivity_ic_data());
                auto capsule =
                    py::capsule(vec, [](void *p) { delete static_cast<std::vector<double> *>(p); });
                return py::array_t<double>(
                    {nt, ns, nic},
                    {static_cast<py::ssize_t>(static_cast<size_t>(ns) * nic * sizeof(double)),
                     static_cast<py::ssize_t>(nic * sizeof(double)),
                     static_cast<py::ssize_t>(sizeof(double))},
                    vec->data(), capsule);
            })
        // GH #196 — observable/expression output sensitivities.
        // Shape (n_times, n_rows, depth), or empty (0,0,0) when not computed.
        // The parameter blocks share the species parameter axis (n_sens_params);
        // the IC blocks share the species IC axis (n_sens_ic_species). The raw
        // row count is recovered from the buffer size.
        //
        // Every one of these blocks projects its row axis by the same rule its
        // name/value columns use, so a row index resolved from
        // observable_names / expression_names addresses the matching row here
        // (GH #202): the observable blocks drop the loader's internal
        // `__bngsim_net_rewrite_obs_*` scaffolding (issue #61) and the
        // expression blocks drop the auto-generated _rateLawN rows.
        .def_property_readonly("observable_sensitivity_data",
                               [](const bngsim::Result &r) {
                                   return sens_block_to_ndarray_3d_rows(
                                       r.observable_sensitivity_data(), r.n_times(),
                                       r.n_sens_params(),
                                       bngsim::public_observable_indices(r.observable_names()));
                               })
        .def_property_readonly("expression_sensitivity_data",
                               [](const bngsim::Result &r) {
                                   return sens_block_to_ndarray_3d_rows(
                                       r.expression_sensitivity_data(), r.n_times(),
                                       r.n_sens_params(),
                                       user_function_indices(r.expression_names()));
                               })
        .def_property_readonly("observable_sensitivity_ic_data",
                               [](const bngsim::Result &r) {
                                   return sens_block_to_ndarray_3d_rows(
                                       r.observable_sensitivity_ic_data(), r.n_times(),
                                       r.n_sens_ic_species(),
                                       bngsim::public_observable_indices(r.observable_names()));
                               })
        .def_property_readonly("expression_sensitivity_ic_data", [](const bngsim::Result &r) {
            return sens_block_to_ndarray_3d_rows(r.expression_sensitivity_ic_data(), r.n_times(),
                                                 r.n_sens_ic_species(),
                                                 user_function_indices(r.expression_names()));
        });

    // ─── The linear-solver route, on a pattern of your own (issue #2167) ─────
    //
    // route_to_sparse_linear_solver (bngsim/sparse_jacobian.hpp) for a Jacobian
    // of n species with nnz structural nonzeros at this density, and KLU's fill
    // estimate lu_fill (-1 for none, as routing_lu_fill gives where no fill test
    // applies). It reads only those three of the pattern, so a test can put the
    // rule's thresholds on either side without building a model to match.
    // BNGSIM_SPARSE_LU_FILL_MAX is read as in a run. Internal, as the leading
    // underscore says.
    m.def(
        "_route_to_sparse_linear_solver",
        [](int n, int nnz, double density, const std::string &jacobian, bool force_dense,
           bool force_sparse, double lu_fill) {
            bngsim::JacobianSparsity sp{};
            sp.n = n;
            sp.nnz = nnz;
            sp.density = density;
            return bngsim::route_to_sparse_linear_solver(sp, n, jacobian, force_dense, force_sparse,
                                                         lu_fill);
        },
        py::arg("n"), py::arg("nnz"), py::arg("density"), py::arg("jacobian") = "auto",
        py::arg("force_dense") = false, py::arg("force_sparse") = false, py::arg("lu_fill") = -1.0,
        "Whether the ODE solver's automatic rule factors a Jacobian of this size, "
        "count, density and LU fill estimate with KLU.");

    // ─── The non-finite forward-sensitivity guard, on a tensor of your own ───
    //
    // Result::to_cdat's writer, over the species a Python Result reports
    // (issue #1505). The solve's post-processing corrects those after the
    // core's copy is written, so Result.to_cdat hands them here, and every
    // .cdat bngsim writes has the one layout. `species` holds exactly the
    // columns to write, in order. Internal, as the leading underscore says.
    m.def(
        "_write_cdat",
        [](const std::string &path,
           py::array_t<double, py::array::c_style | py::array::forcecast> time,
           py::array_t<double, py::array::c_style | py::array::forcecast> species,
           std::vector<std::string> names) {
            if (time.ndim() != 1 || species.ndim() != 2) {
                throw py::value_error("_write_cdat expects a 1-D time and a 2-D "
                                      "(n_times, n_species) array");
            }
            const auto n_rows = static_cast<std::size_t>(species.shape(0));
            const auto n_cols = static_cast<std::size_t>(species.shape(1));
            if (n_rows != static_cast<std::size_t>(time.shape(0)) || n_cols != names.size()) {
                throw py::value_error("_write_cdat: " + std::to_string(time.shape(0)) +
                                      " times and " + std::to_string(names.size()) +
                                      " names for a " + std::to_string(n_rows) + " x " +
                                      std::to_string(n_cols) + " array");
            }
            std::vector<std::size_t> cols(n_cols);
            for (std::size_t j = 0; j < n_cols; ++j) {
                cols[j] = j;
            }
            bngsim::write_cdat(path, time.data(), n_rows, species.data(), n_cols, names, cols);
        },
        py::arg("path"), py::arg("time"), py::arg("species"), py::arg("names"),
        "Write a BNG .cdat file from arrays, in Result::to_cdat's layout.");

    // The guard every ODE run passes through (issue #384), reachable without an
    // ODE run. It exists because the guard's real-model witnesses are all
    // floating-point events: BIOMD0000000480's blow-up is a knife edge that does
    // not occur on every host (issue #389), and every other witness is a defect
    // someone intends to remove (issue #388). Handing the diagnostic a tensor
    // directly is what makes it testable without depending on either.
    //
    // Internal — the leading underscore is the contract. Callers get this guard
    // for free on every run() and have no reason to invoke it by hand.
    m.def(
        "_refuse_nonfinite_sensitivities",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> data,
           std::vector<double> times, std::vector<std::string> col_names, const std::string &axis) {
            if (data.ndim() != 3) {
                throw py::value_error("_refuse_nonfinite_sensitivities expects a 3-D "
                                      "(n_times, n_species, n_cols) array");
            }
            const auto n_times = static_cast<int>(data.shape(0));
            const auto n_species = static_cast<int>(data.shape(1));
            const auto n_cols = static_cast<int>(data.shape(2));
            if (static_cast<int>(times.size()) != n_times) {
                throw py::value_error(
                    "_refuse_nonfinite_sensitivities: " + std::to_string(times.size()) +
                    " times but " + std::to_string(n_times) + " rows in the tensor");
            }
            const double *src = data.data();
            const std::vector<double> flat(src, src + data.size());
            bngsim::refuse_nonfinite_sensitivity_block(flat, times, n_times, n_species, n_cols,
                                                       col_names, axis);
        },
        py::arg("data"), py::arg("times"), py::arg("col_names"),
        py::arg("axis") = "parameter column",
        "Raise RuntimeError if any cell of a (n_times, n_species, n_cols) "
        "sensitivity tensor is non-finite, naming the first affected output "
        "point, every column implicated there, and how those cells split "
        "between inf and nan (GH #394); return None otherwise. The guard "
        "CvodeSimulator applies to every forward-sensitivity run (GH #384), "
        "exposed so it can be tested on a synthesized tensor rather than on a "
        "model that happens to blow up (GH #389). Internal.");

    // ─── NetworkModel ────────────────────────────────────────────────────────
    py::class_<bngsim::NetworkModel::SensSeedEnd>(
        m, "SensitivitySeedEnd", "How the run that left a carry-over sensitivity seed ended.")
        .def_readonly("time", &bngsim::NetworkModel::SensSeedEnd::t,
                      "The time it ended at, or NaN where that is not known.")
        .def_readonly("knows_jump", &bngsim::NetworkModel::SensSeedEnd::knows_jump,
                      "Whether it says what its switches did to the columns at that time.");
    py::class_<bngsim::NetworkModel>(m, "NetworkModel")
        // Factory: from_net (static method)
        .def_static(
            "from_net",
            [](const std::string &path, const std::string &table_dir) {
                try {
                    // Read without Python's lock, so another thread (a bngsim
                    // command's --deadline watchdog, issue #2016) runs during a
                    // long read. The warnings below need the lock back.
                    auto model = [&path, &table_dir] {
                        py::gil_scoped_release unlocked;
                        return bngsim::NetworkModel::from_net(path, table_dir);
                    }();
                    for (const auto &warning : model.load_warnings()) {
                        if (PyErr_WarnEx(PyExc_UserWarning, warning.c_str(), 1) < 0) {
                            throw py::error_already_set();
                        }
                    }
                    return model;
                } catch (const py::error_already_set &) {
                    throw;
                } catch (const std::exception &e) {
                    throw py::value_error(std::string("Failed to load .net file: ") + e.what());
                }
            },
            py::arg("path"), py::arg("table_dir") = "",
            "Load a model from a BNG .net file. A relative tfun('file') path is read "
            "from table_dir where it is given, else from the .net's own directory "
            "(issue #1674).")

        // Clone (deep copy for parallel workers)
        .def("clone", &bngsim::NetworkModel::clone, "Deep copy the model (for parallel workers)")

        // GH #106: True iff the model references rateOf(species) and therefore
        // runs the derivative-probe RHS path.
        .def_property_readonly("uses_rateof", &bngsim::NetworkModel::uses_rateof,
                               "Whether the model uses the SBML rateOf csymbol (GH #106).")
        .def("rateof_ring_refusal", &bngsim::NetworkModel::rateof_ring_refusal,
             "Why the model's right-hand side cannot be evaluated, where the reason is a ring "
             "of derivatives that read each other's rateOf (an algebraic loop, lanl/bngsim#991): "
             "the text names the species. Empty for every other model.")

        // Issue #654: the SSA's piecewise-constant sub-stepping gate. Decided
        // syntactically (does a function name `time`, or read a time-indexed
        // table function) because no finite set of probe values can establish
        // that a function is constant.
        .def_property_readonly("functions_use_time", &bngsim::NetworkModel::functions_use_time,
                               "Whether any function's value can move with simulation time alone "
                               "(issue #654). Gates the SSA's time-dependent sub-stepping.")
        .def_property_readonly(
            "rate_laws_read_clock", &bngsim::NetworkModel::rate_laws_read_clock,
            "Whether a reaction's rate reads the clock, through time, a time-indexed table, or a "
            "function or derived parameter that does; a rate accessor is not the clock (issue "
            "#961). A model whose rates read none has a steady state to solve for.")
        .def_property_readonly(
            "ssa_rates_declined", &bngsim::NetworkModel::ssa_rates_declined,
            "Whether the writer of compiled SSA rates declined this model, or the one it was "
            "cloned from, since its definitions last changed (issue #2371).")
        .def("note_ssa_rates_declined", &bngsim::NetworkModel::note_ssa_rates_declined,
             "Record that the writer of compiled SSA rates declined this model (issue #2371).")
        .def_property_readonly(
            "function_species_reads",
            [](const bngsim::NetworkModel &self) {
                py::dict out;
                const auto &funcs = self.functions();
                const auto &reads = self.function_species_reads();
                for (std::size_t f = 0; f < funcs.size() && f < reads.size(); ++f) {
                    out[py::str(funcs[f].name)] = py::cast(reads[f]);
                }
                return out;
            },
            "The species each function reads, by function name: 0-based species indices, "
            "sorted, through the observables, functions and table-function indexes it names and "
            "the rates it reads, as the Jacobian's pattern reads them (issue #2034).")
        .def_property_readonly(
            "functions_reading_clock",
            [](const bngsim::NetworkModel &self) {
                std::vector<std::string> names;
                const auto &funcs = self.functions();
                for (const int f : self.functions_reading_clock()) {
                    names.push_back(funcs[static_cast<std::size_t>(f)].name);
                }
                return names;
            },
            "The functions whose value moves with the clock (issue #961), by name: a steady "
            "state reports each as NaN.")
        .def_property_readonly(
            "state_reads_clock", &bngsim::NetworkModel::state_reads_clock,
            "Whether the clock reaches what a steady state solves for or reports as the state "
            "(issues #710, #961): a rate law, a species an assignment rule reports, or a "
            "compartment size. find_steady_state refuses such a model, and a time course's "
            "early stop is held off for it; a function that only reports is none of these.")
        .def_property_readonly(
            "ssa_reads_clock",
            [](const bngsim::NetworkModel &self) {
                // A rate rule's target may be a clock (`T' = 1`) whose crossings
                // the breakpoints place.
                for (const auto &rx : self.reactions())
                    if (rx.is_rate_rule_ode)
                        return true;
                if (!self.functions_use_time() && self.n_events() == 0)
                    return false;
                for (const char reads : self.rates_reading_time())
                    if (reads)
                        return true;
                for (int e = 0; e < self.n_events(); ++e)
                    if (self.event_trigger_reads_time(e))
                        return true;
                return false;
            },
            "Whether a reaction rate or an event trigger reads the clock, or the model has "
            "a rate rule (whose target may be a clock): the SSA then needs the model's "
            "breakpoints (issue #719). Decided from the model's text.")

        // T1: RHS observable/function-eval gate instrumentation. For a pure
        // mass-action model the RHS skips update_observables + evaluate_functions
        // (dead work); these expose that gate so tests/benchmarks can prove it.
        .def_property_readonly(
            "rhs_evaluates_observables", &bngsim::NetworkModel::rhs_evaluates_observables,
            "Whether compute_derivs_core refreshes observables/functions on the RHS "
            "(true iff the model has functions; false for pure mass-action).")
        .def_property_readonly("rhs_eval_count", &bngsim::NetworkModel::rhs_eval_count,
                               "Number of RHS (compute_derivs_core) evaluations so far.")
        .def_property_readonly(
            "rhs_observable_eval_count", &bngsim::NetworkModel::rhs_observable_eval_count,
            "Number of RHS evaluations that ran update_observables + evaluate_functions.")
        .def("reset_rhs_counters", &bngsim::NetworkModel::reset_rhs_counters,
             "Reset the RHS instrumentation counters to zero.")
        .def_property_readonly("read_walk_count", &bngsim::NetworkModel::read_walk_count,
                               "Number of times this model walked its function bodies for what the SSA's rates and function groups read (issue #2349). The answers are kept until a body changes and shared with clones made before then, so an engine per batch row walks once in all.")
        .def_property_readonly(
            "function_pass_count", &bngsim::NetworkModel::function_pass_count,
            "Number of evaluate_functions passes so far, from the RHS or elsewhere; "
            "passes over part of the functions (a read plan, the deferred ones) are not "
            "counted. Recording a row's functions is one on the interpreter and none "
            "with the compiled output evaluator, on either path (issue #2162); a check "
            "the run makes at the row counts its own, as a state switch's rest check "
            "does where it reads the flow near the switch's surface. Not reset by "
            "reset_rhs_counters.")

        // T7: per-reported-species volume factor (V_c), in reported-species
        // order. Narrow accessor for the trajectory-output layer's
        // amounts-from-concentrations conversion — avoids materializing the
        // whole model as a Python dict via codegen_data() just to read this.
        .def("reported_volume_factors", &bngsim::NetworkModel::reported_volume_factors,
             "Per-reported-species volume_factor (V_c), in reported-species order.")

        // Parameter access
        .def(
            "set_param",
            [](bngsim::NetworkModel &self, const std::string &name, double value,
               bool force_override) {
                try {
                    self.set_param(name, value, force_override);
                } catch (const bngsim::CompartmentSizeWriteError &e) {
                    // Issue #164 — a refusal, not a lookup failure. The generic
                    // catch below reports every throw as "Parameter not found",
                    // which would bury the one message that says what to do.
                    throw py::value_error(e.what());
                } catch (const std::exception &e) {
                    throw py::key_error(std::string("Parameter not found: ") + name);
                }
            },
            py::arg("name"), py::arg("value"), py::arg("force_override") = false,
            "Set a parameter value by name. `force_override=True` pins a derived "
            "(expression-backed) parameter to the literal regardless of its value, "
            "permanently for this model object (issue #188); an ordinary write "
            "overrides only while the value differs from the expression's, so it "
            "round-trips.")

        .def(
            "get_param",
            [](const bngsim::NetworkModel &self, const std::string &name) {
                try {
                    return self.get_param(name);
                } catch (const std::exception &e) {
                    throw py::key_error(std::string("Parameter not found: ") + name);
                }
            },
            py::arg("name"), "Get a parameter value by name")

        .def(
            "set_params",
            [](bngsim::NetworkModel &self, py::dict params) {
                for (auto item : params) {
                    std::string name = py::str(item.first);
                    double value = item.second.cast<double>();
                    try {
                        self.set_param(name, value);
                    } catch (const bngsim::CompartmentSizeWriteError &e) {
                        throw py::value_error(e.what()); // issue #164, as in set_param
                    } catch (const std::exception &e) {
                        throw py::key_error(std::string("Parameter not found: ") + name);
                    }
                }
            },
            py::arg("params"), "Set multiple parameters from a dict")

        .def_property_readonly("param_names", &bngsim::NetworkModel::param_names,
                               "List of all parameter names")

        // Issue #1703: every parameter's value in one call, for the record a
        // run keeps of the values it started from. A loop of get_param costs
        // about 60 ns a parameter, which a run_until loop of short steps pays
        // on every step.
        .def(
            "get_param_values",
            [](const bngsim::NetworkModel &self) {
                const auto &params = self.parameters();
                py::array_t<double> arr(static_cast<py::ssize_t>(params.size()));
                auto *out = static_cast<double *>(arr.request().ptr);
                for (std::size_t i = 0; i < params.size(); ++i)
                    out[i] = params[i].value;
                return arr;
            },
            "Bulk-copy every parameter's value into a new float64 ndarray, ordered "
            "like param_names: what get_param returns for each, in one call "
            "(issue #1703).")

        .def_property_readonly(
            "param_is_expression",
            [](const bngsim::NetworkModel &self) {
                const auto &params = self.parameters();
                std::vector<bool> out;
                out.reserve(params.size());
                for (const auto &p : params)
                    out.push_back(p.is_expression);
                return out;
            },
            "Per-parameter ``is_expression`` flag (True for derived ConstantExpression "
            "parameters such as BNG2.pl-emitted ``_rateLaw{N}``). Derived means the "
            "expression references another of the model's symbols, which is what makes the "
            "chain rule necessary; a constant written as arithmetic (``gamma 1/7``) is "
            "folded at build and reports False (issue #227).")

        .def_property_readonly(
            "param_is_compartment_size",
            [](const bngsim::NetworkModel &self) {
                const auto &params = self.parameters();
                std::vector<bool> out;
                out.reserve(params.size());
                for (const auto &p : params)
                    out.push_back(p.is_compartment_size);
                return out;
            },
            "Per-parameter flag, parallel to ``param_names``: True for an SBML compartment "
            "size. Issue #170 made such a parameter writable (the storage convention is "
            "re-derived from it), but it is not yet DIFFERENTIABLE, so forward sensitivity "
            "still refuses the column. All False for .net models and for every compartment "
            "promoted to a species (rate-rule / event-resized), which is not a parameter at "
            "all.")

        .def_property_readonly(
            "param_is_internal",
            [](const bngsim::NetworkModel &self) {
                const auto &params = self.parameters();
                std::vector<bool> out;
                out.reserve(params.size());
                for (const auto &p : params)
                    out.push_back(p.is_internal);
                return out;
            },
            "Per-parameter flag, parallel to ``param_names``: True for a slot bngsim "
            "synthesized, which is not a knob of the model. Two kinds — issue #170's "
            "``_V0_<comp>``, a load-time constant other expressions are normalised against, "
            "and issue #227's backing slot for a function's evaluated value, which every "
            "model with a ``functions`` block carries one of per function. Excluded from "
            "``primary_param_names``; ``set_param`` refuses a value-changing write.")

        .def_property_readonly(
            "param_volume_write_refused",
            [](const bngsim::NetworkModel &self) {
                const auto &params = self.parameters();
                std::vector<bool> out;
                out.reserve(params.size());
                for (const auto &p : params)
                    out.push_back(p.volume_write_refused);
                return out;
            },
            "Per-parameter flag, parallel to ``param_names``: True for the residue of "
            "compartment sizes issue #170 could NOT make live, whose value-changing write "
            "``set_param`` still refuses — an assignment-rule compartment, or one whose "
            "storage divide a mass-action reaction shares across two compartments. A subset "
            "of ``param_is_compartment_size``; all False for .net models.")

        .def_property_readonly(
            "param_expressions",
            [](const bngsim::NetworkModel &self) {
                const auto &params = self.parameters();
                std::vector<std::string> out;
                out.reserve(params.size());
                for (const auto &p : params)
                    out.push_back(p.expression);
                return out;
            },
            "Per-parameter defining expression string, parallel to "
            "``param_names`` (empty for primary/constant parameters). Used by the "
            "codegen sensitivity layer to chain-rule ∂(derived IC)/∂primary for "
            "derived-parameter species initial conditions (issue #43).")

        .def_property_readonly(
            "species_ic_param_refs",
            [](const bngsim::NetworkModel &self) {
                py::list out;
                for (const auto &ref : self.species_ic_param_refs())
                    out.append(py::make_tuple(ref.first, ref.second));
                return out;
            },
            "List of (species_idx0, param_idx0) pairs recording each species "
            "whose initial concentration is set by a parameter reference in the "
            ".net ``begin species`` block. Consumed by the forward-sensitivity "
            "IC-seed chain rule (issue #43).")

        .def_property_readonly(
            "species_ic_param_ref_divisors", &bngsim::NetworkModel::species_ic_param_ref_divisors,
            "The divisor resolve_ic_from_param applies to each "
            "``species_ic_param_refs`` entry, in the same order: the compartment "
            "volume for an amount_valued species (whose IC parameter names an "
            "amount over a stored amount/V), else 1.0. The IC-seed chain rule "
            "scales each ∂(IC parameter)/∂primary by its reciprocal (issue #170 "
            "stage 3).")

        .def_property_readonly(
            "compartment_ic_sens_seeds",
            [](const bngsim::NetworkModel &self) {
                py::list out;
                for (const auto &s : self.compartment_ic_sens_seeds())
                    out.append(py::make_tuple(std::get<0>(s), std::get<1>(s), std::get<2>(s)));
                return out;
            },
            "List of (species_idx0, volume_param_idx0, d_ic_d_volume) triples for "
            "the species whose stored initial condition is an amount over a "
            "writable compartment size, so that x(0) = A/V and ∂x(0)/∂V = −x(0)/V "
            "(issue #170 stage 3). Empty for .net, for a model with no writable "
            "size, and after save_concentrations().")

        // State management
        .def("reset", &bngsim::NetworkModel::reset, "Reset species to initial concentrations")

        .def("save_concentrations", &bngsim::NetworkModel::save_concentrations,
             "Snapshot current concentrations as new initial state")

        .def(
            "set_concentration",
            [](bngsim::NetworkModel &self, const std::string &name, double value,
               bool rule_value) {
                try {
                    self.set_concentration(name, value, rule_value);
                } catch (const bngsim::RuleDefinedSpeciesWriteError &e) {
                    // A refusal, not a lookup failure: the catch below reports
                    // every throw as "Species not found".
                    throw py::value_error(e.what());
                } catch (const std::exception &e) {
                    throw py::key_error(std::string("Species not found: ") + name);
                }
            },
            py::arg("name"), py::arg("value"), py::arg("rule_value") = false,
            "Set a single species concentration by name. Raises ValueError for a "
            "value-changing write to a species an assignment rule defines, unless "
            "`rule_value=True`: the write a run makes of the rule's own value.")

        .def(
            "species_is_reactant",
            [](const bngsim::NetworkModel &self, const std::string &name) {
                try {
                    return self.species_is_reactant(name);
                } catch (const std::exception &e) {
                    throw py::key_error(std::string("Species not found: ") + name);
                }
            },
            py::arg("name"),
            "Whether some reaction's rate is taken times the species' slot: it lists the "
            "species among its reactants and multiplies its rate by them.")

        .def("set_species_continuous", &bngsim::NetworkModel::set_species_continuous,
             py::arg("species_idx0"),
             "Issue #1510: mark a loaded species slot a continuous quantity rather than a "
             "molecule count, so SSA/PSA do not round it to a whole number (as "
             "ModelBuilder.set_species_continuous does while a model is built). "
             "Model.from_net marks an sbml_to_net network's assignment-rule targets. No-op "
             "if species_idx0 is out of range.")

        .def(
            "get_concentration",
            [](const bngsim::NetworkModel &self, const std::string &name) {
                try {
                    return self.get_concentration(name);
                } catch (const std::exception &e) {
                    throw py::key_error(std::string("Species not found: ") + name);
                }
            },
            py::arg("name"), "Get a single species concentration by name")

        // ── Bulk state-vector access (GH #102) ───────────────────────────────
        // The per-step state-exchange primitive for driving bngsim as a
        // reaction kernel from an external orchestrator: one Python call
        // marshals the whole live concentration vector, so per-step exchange
        // cost stays negligible next to the ODE solve even at ~100K species.
        .def(
            "get_state",
            [](const bngsim::NetworkModel &self) {
                const auto ns = static_cast<py::ssize_t>(self.n_species());
                py::array_t<double> arr(ns);
                if (ns > 0)
                    self.get_state_into(static_cast<double *>(arr.request().ptr));
                return arr;
            },
            "Bulk-copy all species concentrations into a new float64 ndarray, "
            "ordered like species_names(). O(n_species), one Python call (GH #102).")
        .def(
            "get_initial_state",
            [](const bngsim::NetworkModel &self) {
                const auto ns = static_cast<py::ssize_t>(self.n_species());
                py::array_t<double> arr(ns);
                if (ns > 0)
                    self.get_initial_state_into(static_cast<double *>(arr.request().ptr));
                return arr;
            },
            "Bulk-copy the IC baseline (species[].initial_conc) into a new float64 "
            "ndarray, ordered like species_names(). This is what reset() restores "
            "the live state to, so get_state() != get_initial_state() marks "
            "species whose initial condition an assignment has superseded — the "
            "rows whose parameter-graph ∂x_i(0)/∂p seed no longer applies (GH #113) "
            "— with ic_superseded_species, which holds those a set_param has moved "
            "the condition onto since (issue #2120).")
        .def(
            "set_state",
            [](bngsim::NetworkModel &self,
               py::array_t<double, py::array::c_style | py::array::forcecast> arr) {
                if (arr.ndim() != 1)
                    throw py::value_error("set_state expects a 1-D array");
                if (arr.shape(0) != self.n_species())
                    throw py::value_error("set_state: expected " +
                                          std::to_string(self.n_species()) + " values, got " +
                                          std::to_string(arr.shape(0)));
                if (self.n_species() > 0)
                    self.set_state_from(arr.data());
            },
            py::arg("state"),
            "Bulk-assign all species concentrations from a 1-D float64 ndarray, "
            "ordered like species_names(). O(n_species), one Python call (GH #102).")

        .def_property("current_time", &bngsim::NetworkModel::current_time,
                      &bngsim::NetworkModel::set_current_time,
                      "The model's clock: the time its stored state is at, which a run's "
                      "write-back sets and reset() puts at 0. get_concentration and "
                      "set_concentration read the size of a compartment an assignment rule "
                      "sets at it, over an SSA run's state (issue #1754). Writable so a "
                      "primitive that puts a state back can put its time back with it.")
        .def("ssa_start_amounts", &bngsim::NetworkModel::ssa_start_amounts, py::arg("t"),
             "The amount of each species an SSA run starting at t counts, before it "
             "rounds them, ordered like species_names(): the stored value times "
             "volume_factor, but for a concentration species in a compartment whose size "
             "moves, the stored value times the size at t unless the state is an SSA "
             "run's counts already (issue #1754). Leaves the model as it was.")
        .def_property("ssa_counts_stored", &bngsim::NetworkModel::ssa_counts_stored,
                      &bngsim::NetworkModel::set_ssa_counts_stored,
                      "True iff the species state is one an SSA/PSA run wrote back, which "
                      "holds a concentration species in a compartment whose size moves as its "
                      "count over the load-time size; otherwise such a species holds its "
                      "concentration, and a run turns it into a count at the size the "
                      "compartment has at its start (issue #1463). Set by an SSA run, cleared by "
                      "an ODE run, put back by reset() from the baseline save_concentrations() "
                      "took. Writable so a "
                      "snapshot of the state can carry it.")
        // ── Pre-equilibration / carry-over sensitivity state (GH #210) ───────
        .def_property("ic_state_dirty", &bngsim::NetworkModel::ic_state_dirty,
                      &bngsim::NetworkModel::set_ic_state_dirty,
                      "True iff the current species state is carried-over dynamics from a "
                      "previous run() (not a fresh initial condition). Forward sensitivities "
                      "requested on a dirty state require carry_sensitivities=True (else "
                      "they raise). reset() sets it to the IC baseline's own: clear for the "
                      "declared ICs and for a baseline saved from a state no run advanced, "
                      "set for one that carries its own dx/dθ (GH #81) or was saved from an "
                      "advanced state (issue #1528). save_concentrations() leaves it as it "
                      "is. Writable so a "
                      "protocol primitive that restores a snapshot together with its dx/dθ "
                      "(Simulator.parameter_scan) can put the flag back as it found it; "
                      "setting it by hand otherwise just re-arms (or defeats) the raise.")
        .def_property("advanced_since_baseline", &bngsim::NetworkModel::advanced_since_baseline,
                      &bngsim::NetworkModel::set_advanced_since_baseline,
                      "True iff a run() has advanced the species state since it was last at "
                      "the IC baseline: set at each run's state write-back, cleared by reset() "
                      "and save_concentrations(), left as it is by set_concentration() / "
                      "set_state(), copied by clone(). Where ic_state_dirty is about θ, this "
                      "is about the initial-condition axis: sensitivity_ic seeds e_k from the "
                      "baseline plus literal changes, as on a fresh model, and raises from a "
                      "state a run moved off the baseline (issue #1528). Writable so a "
                      "protocol primitive that puts a captured state back can put the flag "
                      "back with it.")
        .def_property(
            "ic_superseded_species",
            [](const bngsim::NetworkModel &self) {
                const std::vector<int> idx = self.ic_superseded_species();
                py::array_t<int64_t> out(static_cast<py::ssize_t>(idx.size()));
                auto *p = out.mutable_data();
                for (std::size_t i = 0; i < idx.size(); ++i)
                    p[i] = idx[i];
                return out;
            },
            [](bngsim::NetworkModel &self,
               py::array_t<int64_t, py::array::c_style | py::array::forcecast> arr) {
                if (arr.ndim() != 1)
                    throw py::value_error("ic_superseded_species expects a 1-D array");
                std::vector<int> idx(static_cast<std::size_t>(arr.shape(0)));
                const auto *p = arr.data();
                for (std::size_t i = 0; i < idx.size(); ++i)
                    idx[i] = static_cast<int>(p[i]);
                self.set_ic_superseded_species(idx);
            },
            "The 0-based species (int64 ndarray) whose declared initial condition an "
            "assignment has superseded: set_concentration() or Model.set_state() gave each a "
            "value its initial condition did not give it then. Its parameter-graph "
            "sensitivity seed is dropped and set_param() does not re-dose it, even where a "
            "later set_param() moves the condition onto the same value (issue #2120). "
            "Cleared by reset() and save_concentrations(), and for a species by an "
            "assignment that changes it to the value its condition gives; left as it is by an "
            "assignment that does not change the species, and by set_state(), which the "
            "solvers write through; copied by clone(). Writable so a protocol "
            "primitive that puts a captured state back can put the marks back with it.")
        .def(
            "assign_state",
            [](bngsim::NetworkModel &self,
               py::array_t<double, py::array::c_style | py::array::forcecast> arr) {
                if (arr.ndim() != 1)
                    throw py::value_error("assign_state expects a 1-D array");
                if (arr.shape(0) != self.n_species())
                    throw py::value_error("assign_state: expected " +
                                          std::to_string(self.n_species()) + " values, got " +
                                          std::to_string(arr.shape(0)));
                if (self.n_species() > 0)
                    self.assign_state_from(arr.data());
            },
            py::arg("state"),
            "set_state() as a caller assigns the state (Model.set_state): each species the "
            "write changes is marked superseded (ic_superseded_species) exactly where its new "
            "value is not its declared initial condition's, and one it leaves as it is keeps "
            "its mark (issue #2120). set_state() itself marks nothing: the solvers write and "
            "put back states through it.")
        .def("copy_run_state_from", &bngsim::NetworkModel::copy_run_state_from, py::arg("src"),
             "Stand where src stands, as clone() copies it: the species, the clock, the "
             "initial-condition baseline save_concentrations() set, and the flags and dx/dθ "
             "seeds that go with them. For a model and its held copy, which hold the same "
             "species in the same order (issue #2052).")
        .def_property_readonly(
            "ic_baseline_saved", &bngsim::NetworkModel::ic_baseline_saved,
            "True once save_concentrations() has redefined the IC baseline "
            "(species[].initial_conc) to a captured state, so it is no longer the initial "
            "condition the .net / SBML input declares. From that point set_param() stops "
            "re-resolving parameter-named species ICs (issue #79) rather than overwrite a "
            "pre-equilibrated baseline; use set_concentration() to dose such a protocol. "
            "Latching — there is no un-save — and carried by clone().")
        // ── Event state carried between runs (issue #693) ────────────────────
        .def(
            "event_carry",
            [](const bngsim::NetworkModel &self) { return event_carry_to_py(self.event_carry()); },
            "The event state the last run left for a run that continues it (issue "
            "#693): None, or (t, trigger truth per event, [(event index, apply time, "
            "frozen values)] for the delayed executions not yet applied). After a held "
            "run that slid along a switch's threshold there is a fourth, what it leaves "
            "of that. A run starting at t continues it; any other run is a fresh start.")
        .def(
            "set_event_carry",
            [](bngsim::NetworkModel &self, py::object carry) {
                self.set_event_carry(event_carry_from_py(carry));
            },
            py::arg("carry"),
            "Install a carry in event_carry()'s form (None: a fresh start). Checked "
            "against this model's events.")
        .def(
            "event_carry_state",
            [](const bngsim::NetworkModel &self) -> py::object {
                const auto &h = self.event_carry_history();
                if (!self.event_carry().valid && h.empty() && !self.ssa_counts_stored())
                    return py::none();
                py::list hist;
                for (const auto &c : h)
                    hist.append(event_carry_to_py(c));
                return py::make_tuple(event_carry_to_py(self.event_carry()), hist,
                                      self.event_carry_evicted_t(), self.ssa_counts_stored());
            },
            "The carry together with the trajectory's leg ends a rollback can return "
            "to (issue #693), opaque, for set_event_carry_state: what a protocol "
            "primitive that rewinds the state and the clock saves and puts back. "
            "With it, whether the state is an SSA run's counts (ssa_counts_stored, "
            "issue #1463), which goes with the state as the events do.")
        .def(
            "set_event_carry_state",
            [](bngsim::NetworkModel &self, py::object state) {
                if (state.is_none()) {
                    self.clear_event_carry();
                    self.set_ssa_counts_stored(false);
                    return;
                }
                auto tup = state.cast<py::tuple>();
                if (tup.size() != 4)
                    throw py::value_error("set_event_carry_state expects what "
                                          "event_carry_state() returned");
                std::deque<bngsim::NetworkModel::EventCarry> hist;
                for (auto c : tup[1].cast<py::list>())
                    hist.push_back(event_carry_from_py(py::reinterpret_borrow<py::object>(c)));
                self.set_event_carry_state(event_carry_from_py(tup[0]), std::move(hist),
                                           tup[2].cast<double>());
                self.set_ssa_counts_stored(tup[3].cast<bool>());
            },
            py::arg("state"), "Put back what event_carry_state() returned (None clears).")
        .def("rewind_event_carry", &bngsim::NetworkModel::rewind_event_carry, py::arg("t"),
             "Move the events to the trajectory's leg end at time t, for a caller that "
             "rolls the clock there (issue #693): 1 when there is one, -1 when t is "
             "older than the retained leg ends and some were dropped, 0 otherwise. "
             "Nothing changes unless 1.")
        .def_property_readonly(
            "has_pending_sensitivity_seed",
            [](const bngsim::NetworkModel &self) { return !self.pending_sens_seed().empty(); },
            "True iff a forward-sensitivity carry-over seed (dx/dθ) from a prior "
            "phase is pending, ready to seed a carry_sensitivities=True run (GH #210).")
        .def(
            "pending_sensitivity_seed",
            [](const bngsim::NetworkModel &self) {
                const auto &seed = self.pending_sens_seed();
                const auto np =
                    static_cast<py::ssize_t>(self.pending_sens_seed_param_names().size());
                const auto ns = static_cast<py::ssize_t>(self.n_species());
                if (seed.empty() || np == 0) {
                    return py::array_t<double>(std::vector<py::ssize_t>{0, 0});
                }
                py::array_t<double> arr(std::vector<py::ssize_t>{ns, np});
                double *dst = static_cast<double *>(arr.request().ptr);
                for (size_t i = 0; i < seed.size(); ++i)
                    dst[i] = seed[i];
                return arr;
            },
            "The pending carry-over forward-sensitivity seed dx/dθ as an "
            "(n_species, n_params) ndarray, or shape (0, 0) when none is pending. "
            "Columns are pending_sensitivity_seed_param_names() (GH #210).")
        .def_property_readonly(
            "pending_sensitivity_seed_param_names",
            &bngsim::NetworkModel::pending_sens_seed_param_names,
            "Parameter names labeling the columns of pending_sensitivity_seed() (GH #210).")
        .def_property_readonly(
            "pending_sensitivity_seed_end",
            [](const bngsim::NetworkModel &self) { return self.pending_sens_seed_end(); },
            "How the run that left pending_sensitivity_seed() ended: a copy, to hand back "
            "to set_pending_sensitivity_seed() with the seed.")
        .def(
            "set_pending_sensitivity_seed",
            [](bngsim::NetworkModel &self,
               py::array_t<double, py::array::c_style | py::array::forcecast> arr,
               std::vector<std::string> param_names,
               std::optional<bngsim::NetworkModel::SensSeedEnd> end) {
                if (arr.ndim() != 2)
                    throw py::value_error("set_pending_sensitivity_seed expects a 2-D "
                                          "(n_species, n_params) array");
                if (param_names.empty() && arr.size() == 0) {
                    self.clear_pending_sens_seed();
                    return;
                }
                if (arr.shape(0) != self.n_species())
                    throw py::value_error("set_pending_sensitivity_seed: expected " +
                                          std::to_string(self.n_species()) + " rows, got " +
                                          std::to_string(arr.shape(0)));
                if (arr.shape(1) != static_cast<py::ssize_t>(param_names.size()))
                    throw py::value_error(
                        "set_pending_sensitivity_seed: " + std::to_string(arr.shape(1)) +
                        " columns but " + std::to_string(param_names.size()) +
                        " param_names — the columns must be labeled 1:1");
                const double *src = arr.data();
                std::vector<double> seed(src, src + arr.size());
                self.set_pending_sens_seed(std::move(seed), std::move(param_names),
                                           end.value_or(self.pending_sens_seed_end()));
            },
            py::arg("seed"), py::arg("param_names"), py::arg("end") = py::none(),
            "Install a carry-over forward-sensitivity seed dx/dθ from an "
            "(n_species, n_params) ndarray whose columns are ``param_names``, as a "
            "subsequent carry_sensitivities=True run would consume. This is the "
            "write half of pending_sensitivity_seed(): it lets a protocol "
            "primitive restore a species state TOGETHER WITH its θ-derivative — "
            "set_state()/restore_concentrations() alone drop the derivative, which "
            "is what blocked carrying sensitivities from a pre-equilibration into "
            "a parameter scan (GH #81). ``end`` is how the run that left the seed "
            "ended, by default that of the seed already pending. An empty array "
            "with empty param_names clears the pending seed.")
        .def_property_readonly("has_baseline_sensitivity_seed",
                               &bngsim::NetworkModel::has_baseline_sens_seed,
                               "True iff the IC baseline itself carries a dx/dθ — i.e. "
                               "save_concentrations() redefined the baseline to a pre-equilibrated "
                               "state, so reset() returns to a θ-dependent initial condition and "
                               "restores its derivative with it (GH #81).")

        // ── Functional analytical Jacobian (GH #76) ──────────────────────────
        // Python (bngsim._jacobian) reads this context, differentiates each
        // Functional rate law with sympy, and writes the result back via
        // set_functional_jacobian. The engine never calls Python.
        .def(
            "functional_jacobian_context",
            [](const bngsim::NetworkModel &self) {
                codegen_visit::PySink sink;
                return py::dict(codegen_visit::functional_jacobian_context(self, sink));
            },
            "Read-only context for the Python analytical-Jacobian differentiator (GH #76).")

        .def(
            "set_functional_jacobian",
            [](bngsim::NetworkModel &self, const py::list &terms) {
                std::vector<bngsim::FunctionalJacobianInput> inputs;
                for (const auto &item : terms) {
                    auto tup = item.cast<py::tuple>();
                    bngsim::FunctionalJacobianInput in;
                    in.rxn_idx = tup[0].cast<int>();
                    in.per_observable = tup[1].cast<bool>();
                    for (const auto &dt : tup[2].cast<py::list>()) {
                        auto p = dt.cast<py::tuple>();
                        in.deriv_terms.emplace_back(p[0].cast<int>(), p[1].cast<std::string>());
                    }
                    inputs.push_back(std::move(in));
                }
                return self.set_functional_jacobian(inputs);
            },
            py::arg("terms"),
            "Compile and attach symbolically-derived Functional Jacobian terms "
            "(GH #76). Returns True if the analytical Jacobian was populated; "
            "last_functional_jacobian_decline() says why it was not.")

        // Issue #534: the gate's verdict as data. None after a
        // set_functional_jacobian that returned True (and before any call);
        // otherwise the kind of refusal and what it names — for the self-check's
        // verdicts the probe, the entry and both values, which used to exist
        // only on stderr under BNGSIM_JAC_DEBUG=1. bngsim._jacobian folds it into
        // Model.analytical_jacobian_status with species names.
        .def(
            "last_functional_jacobian_decline",
            [](const bngsim::NetworkModel &self) -> py::object {
                const auto &d = self.last_functional_jacobian_decline();
                if (d.kind == bngsim::FunctionalJacobianDecline::Kind::None)
                    return py::none();
                py::dict out;
                out["kind"] = d.kind_name();
                out["rxn_idx"] = d.rxn_idx;
                out["per_observable"] = d.per_observable;
                out["target_idx"] = d.target_idx;
                out["row"] = d.row;
                out["col"] = d.col;
                out["probe"] = d.probe;
                out["analytical"] = d.analytical;
                out["finite_difference"] = d.finite_difference;
                out["n_nonfinite"] = d.n_nonfinite;
                out["detail"] = d.detail;
                return out;
            },
            "Why the last set_functional_jacobian call returned False, or None after "
            "one that returned True (issue #534). A dict: 'kind' ('fd_mismatch', "
            "'nonfinite_entry', 'term_outside_pattern', 'compile_failed', "
            "'bad_reaction_index', 'bad_observable_index', 'baked_volume', "
            "'no_sparsity'); 'rxn_idx', 'per_observable' and 'target_idx' for the "
            "term the decline came from; 'row' and 'col' (0-based species indices) "
            "for the entry; 'probe' (0 is the seed state), 'analytical' and "
            "'finite_difference' for the self-check's verdicts; 'n_nonfinite' for "
            "how many entries were non-finite; 'detail' for a compiler's message.")

        .def_property_readonly("analytical_jacobian_complete",
                               &bngsim::NetworkModel::analytical_jacobian_complete,
                               "True iff the analytical Jacobian covers every reaction "
                               "(Elementary + attached Functional terms). GH #76.")

        // Test hooks (GH #76): RHS and the assembled dense analytical Jacobian
        // at an arbitrary (t, conc), for the entrywise finite-difference check.
        // Both hooks refuse a state of the wrong length (issue #508): the C++
        // evaluators read exactly n_species() entries, so a shorter vector —
        // a Result.species row on a model with event-promoted state — used to
        // be read past its end, and the answer depended on what lay there.
        .def(
            "_eval_rhs",
            [](bngsim::NetworkModel &self, double t, const std::vector<double> &conc) {
                int ns = self.n_species();
                if (static_cast<int>(conc.size()) != ns)
                    throw py::value_error("_eval_rhs: expected " + std::to_string(ns) +
                                          " species values, got " + std::to_string(conc.size()));
                std::vector<double> y = conc, dydt(ns, 0.0);
                // A diagnostic leaves the model as it found it: compute_derivs
                // evaluates the observables and functions at (t, conc), and the
                // clock-detection probe that runs before every SSA run would
                // otherwise leave them, and the clock, there.
                const auto &sp = self.species();
                std::vector<double> y_model(sp.size());
                for (std::size_t i = 0; i < sp.size(); ++i)
                    y_model[i] = sp[i].concentration;
                const double t_model = self.current_time();
                // (A ring of rates on each other's rateOf has no right-hand
                // side, lanl/bngsim#991: said here, where the solvers say it.)
                if (std::string why = self.rateof_ring_refusal(); !why.empty()) {
                    throw std::runtime_error(why);
                }
                self.compute_derivs(t, y.data(), dydt.data());
                self.set_current_time(t_model);
                self.update_observables(y_model.data());
                self.evaluate_functions(t_model);
                return dydt;
            },
            py::arg("t"), py::arg("conc"),
            "Evaluate dy/dt at (t, conc), leaving the model as it was. Test/diagnostic hook.")
        .def(
            "_dense_analytical_jacobian",
            [](bngsim::NetworkModel &self, double t, const std::vector<double> &conc) {
                int ns = self.n_species();
                if (static_cast<int>(conc.size()) != ns)
                    throw py::value_error("_dense_analytical_jacobian: expected " +
                                          std::to_string(ns) + " species values, got " +
                                          std::to_string(conc.size()));
                std::vector<double> y = conc,
                                    jac(static_cast<size_t>(ns) * static_cast<size_t>(ns), 0.0);
                self.fill_dense_analytical_jacobian(t, y.data(), jac.data());
                return jac; // flat column-major: jac[j*ns + i] = ∂f_i/∂x_j
            },
            py::arg("t"), py::arg("conc"),
            "Assemble the dense analytical Jacobian at (t, conc), flat "
            "column-major. Test/diagnostic hook for the FD cross-check. GH #76.")

        // Issue #2051: a held copy, whose switches read a branch vector b in
        // place of a live comparison, and the probes that read the live one.
        // Private: bngsim._held builds both.
        .def(
            "_held_copy",
            [](const bngsim::NetworkModel &self, const std::vector<std::string> &branches,
               const std::vector<std::pair<std::string, std::string>> &functions,
               const std::vector<std::pair<std::string, std::string>> &parameters,
               const std::vector<std::pair<int, std::string>> &triggers) {
                bngsim::NetworkModel::HeldSpec spec;
                spec.branches = branches;
                spec.functions = functions;
                spec.parameters = parameters;
                spec.triggers = triggers;
                return self.held_copy(spec);
            },
            py::arg("branches"), py::arg("functions"), py::arg("parameters"),
            py::arg("triggers") = std::vector<std::pair<int, std::string>>{},
            "A copy whose named functions and derived parameters compute the given "
            "texts, with one internal parameter per name in branches, each 0 until "
            "set (issue #2051), and whose events by index have the given trigger "
            "texts (issue #2375).")
        .def(
            "_copy_param_pins_from",
            [](bngsim::NetworkModel &self, const bngsim::NetworkModel &src) {
                try {
                    return self.copy_param_pins_from(src);
                } catch (const std::invalid_argument &e) {
                    throw py::value_error(e.what());
                }
            },
            py::arg("src"),
            "Hold each derived parameter's pin as src holds it, for a model and its held "
            "copy: which follow their expressions, which keep the value they hold, and which "
            "have dropped their expressions for good. A parameter made to follow its "
            "expression again is derived again, from this model's own. Returns whether any "
            "pin moved.")
        .def(
            "_holds_the_params_of",
            [](const bngsim::NetworkModel &self, const bngsim::NetworkModel &src) {
                return self.holds_the_params_of(src);
            },
            py::arg("src"),
            "Whether each of src's parameters that is not internal has its value here, NaN "
            "for NaN, and each derived one its pin: whether a carry of src's parameters into "
            "this copy of it would write nothing.")
        .def(
            "_set_branch_values",
            [](bngsim::NetworkModel &self, const std::vector<double> &values) {
                self.set_branch_values(values);
            },
            py::arg("values"), "Set the branch slots of a held copy, in their order.")
        .def_property_readonly(
            "_branch_values",
            [](const bngsim::NetworkModel &self) { return self.branch_values(); },
            "The branch slots of a held copy, in their order (empty on any other model).")
        .def(
            "_set_probes",
            [](bngsim::NetworkModel &self, const std::vector<std::string> &texts) {
                self.set_probes(texts);
            },
            py::arg("texts"), "Compile texts for _evaluate_probes, in place of any before.")
        .def(
            "_evaluate_probes",
            [](bngsim::NetworkModel &self, double t, const std::vector<double> &conc) {
                int ns = self.n_species();
                if (static_cast<int>(conc.size()) != ns)
                    throw py::value_error("_evaluate_probes: expected " + std::to_string(ns) +
                                          " species values, got " + std::to_string(conc.size()));
                return self.evaluate_probes(t, conc.data());
            },
            py::arg("t"), py::arg("conc"),
            "The probes' values at (t, conc), leaving the model as it was.")
        .def(
            "_evaluate_at",
            [](bngsim::NetworkModel &self, double t, const std::vector<double> &conc) {
                int ns = self.n_species();
                if (static_cast<int>(conc.size()) != ns)
                    throw py::value_error("_evaluate_at: expected " + std::to_string(ns) +
                                          " species values, got " + std::to_string(conc.size()));
                self.update_observables(conc.data());
                self.evaluate_functions(t);
            },
            py::arg("t"), py::arg("conc"),
            "Evaluate the observables and functions at (t, conc), and leave them so.")

        // Test hooks (issue #1278): what the read-ahead refreshes to read the
        // event triggers, and its values against a whole evaluation at a state.
        .def(
            "_trigger_read_plan",
            [](const bngsim::NetworkModel &self) {
                const auto &plan = self.trigger_read_plan();
                const auto obs = self.observable_names();
                const auto fns = self.function_names();
                py::list o, f;
                for (int i : plan.observables)
                    o.append(obs[static_cast<size_t>(i)]);
                for (int i : plan.functions)
                    f.append(fns[static_cast<size_t>(i)]);
                py::dict d;
                d["full"] = plan.full;
                d["observables"] = o;
                d["functions"] = f;
                return d;
            },
            "The observables and functions the read-ahead refreshes to read the event "
            "triggers, or full=True where it syncs the model whole (issue #1278).")
        .def(
            "_trigger_read_plan_values",
            [](bngsim::NetworkModel &self, double t, const std::vector<double> &conc) {
                const int ns = self.n_species();
                if (static_cast<int>(conc.size()) != ns)
                    throw py::value_error("_trigger_read_plan_values: expected " +
                                          std::to_string(ns) + " species values, got " +
                                          std::to_string(conc.size()));
                // The species are written as the read-ahead writes them, not
                // through set_state_from, which drops a pending carry-over
                // sensitivity seed (GH #210). The values are the slots the
                // refresh wrote, which a trigger reads, not a re-evaluation.
                auto &sp = const_cast<std::vector<bngsim::Species> &>(self.species());
                std::vector<double> saved(sp.size());
                for (std::size_t i = 0; i < sp.size(); ++i) {
                    saved[i] = sp[i].concentration;
                    sp[i].concentration = conc[i];
                }
                const double t_model = self.current_time();
                const bngsim::NetworkModel::ReadPlan plan = self.trigger_read_plan();
                self.evaluate_read_plan(t, conc.data(), plan);
                const std::vector<double> planned = self.function_value_cache();
                self.update_observables(conc.data());
                self.evaluate_functions(t);
                const std::vector<double> whole = self.function_value_cache();
                for (std::size_t i = 0; i < sp.size(); ++i)
                    sp[i].concentration = saved[i];
                self.update_observables(saved.data());
                self.evaluate_functions(t_model);
                return py::make_tuple(planned, whole);
            },
            py::arg("t"), py::arg("conc"),
            "Function values after the read-ahead's refresh at (t, conc), and after a "
            "whole evaluation there; the model is left as it was (issue #1278).")

        // ── Public evaluators (issue #523) ──────────────────────────────────
        // The C++ names, bound one-to-one, so a reader of model.hpp finds the
        // same surface here; Model.rhs/jacobian/propensities/stoichiometry_matrix
        // wrap these with the array conventions a NumPy caller expects. Each
        // releases the GIL around the C++ call, as find_steady_state does, so
        // clone workers on a thread pool can evaluate in parallel; the argument
        // checks and the output allocation happen before the release, and the
        // evaluators call nothing that needs the interpreter.
        .def(
            "compute_derivs",
            [](bngsim::NetworkModel &self, double t,
               py::array_t<double, py::array::c_style | py::array::forcecast> conc) {
                const double *y = state_arg(self, conc, "compute_derivs");
                const KeepModelClock keep_clock(self);
                const auto ns = static_cast<py::ssize_t>(self.n_species());
                // (A ring of rates on each other's rateOf has no right-hand
                // side, lanl/bngsim#991: said here, where the solvers say it.)
                if (std::string why = self.rateof_ring_refusal(); !why.empty()) {
                    throw std::runtime_error(why);
                }
                py::array_t<double> out(ns);
                if (ns > 0) {
                    double *o = static_cast<double *>(out.request().ptr);
                    py::gil_scoped_release release;
                    self.compute_derivs(t, y, o);
                }
                return out;
            },
            py::arg("t"), py::arg("conc"),
            "dy/dt at (t, conc) as a float64 ndarray (n_species,): the interpreted RHS "
            "the CVODE callback evaluates, with the same observable/function refresh "
            "(rhs_evaluates_observables) against the live parameters. Leaves the "
            "stored concentrations untouched. Issue #523.")
        .def(
            "fill_dense_analytical_jacobian",
            [](bngsim::NetworkModel &self, double t,
               py::array_t<double, py::array::c_style | py::array::forcecast> conc) {
                const double *y = state_arg(self, conc, "fill_dense_analytical_jacobian");
                const KeepModelClock keep_clock(self);
                const int ns = self.n_species();
                std::vector<double> jac(static_cast<size_t>(ns) * ns, 0.0);
                if (ns > 0) {
                    py::gil_scoped_release release;
                    self.fill_dense_analytical_jacobian(t, y, jac.data());
                }
                return colmajor_to_ndarray_2d(jac, ns);
            },
            py::arg("t"), py::arg("conc"),
            "The analytical Jacobian at (t, conc) as a float64 ndarray (n_species, "
            "n_species), J[i, j] = ∂f_i/∂x_j. Only the closed-form terms the model "
            "carries: check analytical_jacobian_complete first, or the matrix is "
            "partial. Issue #523.")
        .def(
            "fill_dense_fd_jacobian",
            [](bngsim::NetworkModel &self, double t,
               py::array_t<double, py::array::c_style | py::array::forcecast> conc) {
                const double *y = state_arg(self, conc, "fill_dense_fd_jacobian");
                const KeepModelClock keep_clock(self);
                const int ns = self.n_species();
                std::vector<double> jac(static_cast<size_t>(ns) * ns, 0.0);
                if (ns > 0) {
                    py::gil_scoped_release release;
                    self.fill_dense_fd_jacobian(t, y, jac.data());
                }
                return colmajor_to_ndarray_2d(jac, ns);
            },
            py::arg("t"), py::arg("conc"),
            "The one-sided finite-difference Jacobian of compute_derivs at (t, conc) "
            "as a float64 ndarray (n_species, n_species), J[i, j] = ∂f_i/∂x_j, "
            "stepped by the steady-state solver's own rule. Issue #523.")
        .def(
            "fill_dense_dual_jacobian",
            [](bngsim::NetworkModel &self, double t,
               py::array_t<double, py::array::c_style | py::array::forcecast> conc,
               int side) -> py::object {
                const double *y = state_arg(self, conc, "fill_dense_dual_jacobian");
                const KeepModelClock keep_clock(self);
                const int ns = self.n_species();
                if (side < -1 || side > 1) {
                    throw py::value_error("fill_dense_dual_jacobian: side must be -1, 0 or 1");
                }
                std::vector<double> jac(static_cast<size_t>(ns) * ns, 0.0);
                bool ok = true;
                bool tied = false;
                bool jumped = false;
                if (ns > 0) {
                    py::gil_scoped_release release;
                    ok = self.fill_dense_dual_jacobian(
                        t, y, jac.data(), static_cast<bngsim::DualTie>(side), &tied, &jumped);
                }
                if (!ok) {
                    return py::none();
                }
                return py::make_tuple(colmajor_to_ndarray_2d(jac, ns), tied, jumped);
            },
            py::arg("t"), py::arg("conc"), py::arg("side") = 0,
            "The Jacobian at (t, conc), exact, by dual numbers through the interpreter "
            "(issue #1330), as a (float64 ndarray (n_species, n_species), tied, jumped) "
            "triple; None where the model has no dual evaluation (dual_unsupported_reason) "
            "or its values are not the right-hand side's. `tied` is whether the state sits "
            "where a law changes branch; `side` (0, 1, -1) decides such a point as the "
            "interpreter does, or from above or below along each column's direction, and "
            "`jumped` whether a law's value jumps there from that side.")
        .def("dual_unsupported_reason", &bngsim::NetworkModel::dual_unsupported_reason,
             "Empty where the model's right-hand side and functions can be evaluated on "
             "dual numbers (issue #1330); else what it lacks.")
        .def("dual_lead_evaluations", &bngsim::NetworkModel::dual_lead_evaluations,
             "How many evaluations the dual-number fills have run on duals that hold a "
             "leading term since the model's dual evaluation was last built: one for each "
             "column or parameter at which a leading term begins (a pole or a fold at a "
             "species at 0), and none for any other (issue #2279). For tests.")
        .def(
            "fill_dense_fd_jacobian_own_step",
            [](bngsim::NetworkModel &self, double t,
               py::array_t<double, py::array::c_style | py::array::forcecast> conc,
               py::array_t<double, py::array::f_style | py::array::forcecast> floored) {
                const double *y = state_arg(self, conc, "fill_dense_fd_jacobian_own_step");
                const KeepModelClock keep_clock(self);
                const int ns = self.n_species();
                if (floored.ndim() != 2 || floored.shape(0) != ns || floored.shape(1) != ns) {
                    throw py::value_error("fill_dense_fd_jacobian_own_step: floored must be "
                                          "(n_species, n_species)");
                }
                std::vector<double> jac(static_cast<size_t>(ns) * ns, 0.0);
                std::vector<int> changed;
                if (ns > 0) {
                    py::gil_scoped_release release;
                    changed =
                        self.fill_dense_fd_jacobian_own_step(t, y, floored.data(), jac.data());
                }
                return py::make_tuple(colmajor_to_ndarray_2d(jac, ns), changed);
            },
            py::arg("t"), py::arg("conc"), py::arg("floored"),
            "The finite-difference Jacobian `floored` (fill_dense_fd_jacobian at the "
            "same point) with the columns of species far below the state's scale taken "
            "at their own step where the rules of fd_own_step_columns allow, and the "
            "species (0-based) whose columns that changed. Issue #1002.")
        .def(
            "fill_dense_fd_jacobian_half_step",
            [](bngsim::NetworkModel &self, double t,
               py::array_t<double, py::array::c_style | py::array::forcecast> conc,
               py::array_t<double, py::array::f_style | py::array::forcecast> floored) {
                const double *y = state_arg(self, conc, "fill_dense_fd_jacobian_half_step");
                const KeepModelClock keep_clock(self);
                const int ns = self.n_species();
                if (floored.ndim() != 2 || floored.shape(0) != ns || floored.shape(1) != ns) {
                    throw py::value_error("fill_dense_fd_jacobian_half_step: floored must be "
                                          "(n_species, n_species)");
                }
                std::vector<double> jac(static_cast<size_t>(ns) * ns, 0.0);
                std::vector<int> taken;
                if (ns > 0) {
                    py::gil_scoped_release release;
                    taken = self.fill_dense_fd_jacobian_half_step(t, y, floored.data(), jac.data());
                }
                return py::make_tuple(colmajor_to_ndarray_2d(jac, ns), taken);
            },
            py::arg("t"), py::arg("conc"), py::arg("floored"),
            "The finite-difference Jacobian `floored` (fill_dense_fd_jacobian at the "
            "same point) with the columns of species far below the state's scale, and "
            "of species at 0, taken whole at half the floored step "
            "(fd_half_step_columns), and the species (0-based) whose columns were "
            "taken. Issue #1002.")
        .def(
            "fill_sparse_analytical_jacobian",
            [](bngsim::NetworkModel &self, double t,
               py::array_t<double, py::array::c_style | py::array::forcecast> conc) {
                const double *y = state_arg(self, conc, "fill_sparse_analytical_jacobian");
                const KeepModelClock keep_clock(self);
                const int ns = self.n_species();
                const auto &sp = self.jacobian_sparsity();
                const auto nnz = static_cast<py::ssize_t>(ns > 0 ? sp.col_ptrs[ns] : 0);
                py::array_t<double> out(nnz);
                if (nnz > 0) {
                    double *o = static_cast<double *>(out.request().ptr);
                    py::gil_scoped_release release;
                    self.fill_sparse_analytical_jacobian(t, y, o);
                }
                return out;
            },
            py::arg("t"), py::arg("conc"),
            "The analytical Jacobian at (t, conc) as the float64 value array (nnz,) of "
            "the CSC pattern jacobian_sparsity describes. Same completeness caveat as "
            "fill_dense_analytical_jacobian. Issue #523.")
        .def_property_readonly(
            "jacobian_sparsity",
            [](const bngsim::NetworkModel &self) {
                const auto &sp = self.jacobian_sparsity();
                py::dict out;
                out["n"] = sp.n;
                out["nnz"] = sp.nnz;
                out["density"] = sp.density;
                out["lu_fill_estimate"] = self.estimated_lu_fill();
                out["col_ptrs"] = py::array_t<int64_t>(static_cast<py::ssize_t>(sp.col_ptrs.size()),
                                                       sp.col_ptrs.data());
                out["row_indices"] = py::array_t<int64_t>(
                    static_cast<py::ssize_t>(sp.row_indices.size()), sp.row_indices.data());
                return out;
            },
            "The structural Jacobian sparsity pattern in CSC form: n, nnz, density, "
            "col_ptrs (n+1, int64) and row_indices (nnz, int64), copied. Conservative "
            "for a model with Functional rate laws. Issue #523. Also lu_fill_estimate: "
            "nnz(L+U)/n^2 KLU's symbolic analysis predicts for the Newton matrix, which "
            "the linear-solver routing consults (-1 on a build without KLU).")
        .def(
            "compute_propensity",
            [](bngsim::NetworkModel &self, int rxn_index,
               py::array_t<double, py::array::c_style | py::array::forcecast> conc) {
                const double *y = state_arg(self, conc, "compute_propensity");
                return self.compute_propensity(rxn_index, y);
            },
            py::arg("rxn_index"), py::arg("conc"),
            "One reaction's SSA propensity at conc (0-based rxn_index), reading the "
            "observable totals and function-bound parameters the model currently "
            "holds — the per-reaction body of the SSA propensity pass, without its "
            "refresh. Use compute_propensities for the refreshed vector. Issue #523.")
        .def(
            "compute_propensities",
            [](bngsim::NetworkModel &self, double t,
               py::array_t<double, py::array::c_style | py::array::forcecast> conc) {
                const double *y = state_arg(self, conc, "compute_propensities");
                const KeepModelClock keep_clock(self);
                const auto nr = static_cast<py::ssize_t>(self.n_reactions());
                py::array_t<double> out(nr);
                if (nr > 0) {
                    double *o = static_cast<double *>(out.request().ptr);
                    py::gil_scoped_release release;
                    self.compute_propensities(t, y, o);
                }
                return out;
            },
            py::arg("t"), py::arg("conc"),
            "Every reaction's SSA propensity at (t, conc) as a float64 ndarray "
            "(n_reactions,): the SSA loop's observable/function refresh followed by "
            "compute_propensity per reaction. SSA volume convention (amount/time), "
            "not the ODE rate. Issue #523.")
        .def(
            "stoichiometry",
            [](const bngsim::NetworkModel &self) {
                const auto &entries = self.stoichiometry();
                const auto n = static_cast<py::ssize_t>(entries.size());
                py::array_t<int64_t> species(n), reaction(n);
                py::array_t<double> coeff(n);
                auto sp = species.mutable_unchecked<1>();
                auto rx = reaction.mutable_unchecked<1>();
                auto cf = coeff.mutable_unchecked<1>();
                for (py::ssize_t k = 0; k < n; ++k) {
                    sp(k) = entries[static_cast<size_t>(k)].species_index;
                    rx(k) = entries[static_cast<size_t>(k)].reaction_index;
                    cf(k) = entries[static_cast<size_t>(k)].coefficient;
                }
                py::dict out;
                out["species_index"] = std::move(species);
                out["reaction_index"] = std::move(reaction);
                out["coefficient"] = std::move(coeff);
                return out;
            },
            "The StoichEntry list as three parallel arrays — species_index and "
            "reaction_index (int64, 1-BASED, as the C++ struct holds them) and "
            "coefficient (float64, the NET coefficient: products positive, reactants "
            "negative, one entry per (species, reaction) pair). Issue #523.")
        .def_property_readonly(
            "species_is_fixed",
            [](const bngsim::NetworkModel &self) {
                std::vector<bool> out;
                for (const auto &sp : self.species())
                    out.push_back(sp.fixed);
                return out;
            },
            "Per-species flag, in species order: True for a $-prefixed boundary "
            "species, whose derivative the RHS zeroes and which the SSA step never "
            "updates. Issue #523.")

        // Dense analytical-Jacobian scatter plan for the codegen .so (GH #76
        // Task 4); see codegen_visit::codegen_jacobian_plan.
        .def(
            "codegen_jacobian_plan",
            [](const bngsim::NetworkModel &self) {
                codegen_visit::PySink sink;
                return py::dict(codegen_visit::codegen_jacobian_plan(self, sink));
            },
            "Dense analytical-Jacobian scatter plan (Elementary + MM, rows "
            "resolved) for the codegen .so. GH #76 Task 4.")

        .def(
            "_eval_functions",
            [](bngsim::NetworkModel &self, double t, const std::vector<double> &conc) {
                self.update_observables(conc.data());
                self.evaluate_functions(t);
                py::dict out;
                auto names = self.function_names();
                auto vals = self.function_values();
                for (size_t i = 0; i < names.size(); ++i)
                    out[py::str(names[i])] = vals[i];
                return out;
            },
            py::arg("t"), py::arg("conc"),
            "Evaluate functions at (t, conc) → {name: value}. Test/diagnostic hook.")

        // Dimensions
        .def_property_readonly("n_species", &bngsim::NetworkModel::n_species)
        .def_property_readonly("n_reactions", &bngsim::NetworkModel::n_reactions)
        .def_property_readonly("n_observables", &bngsim::NetworkModel::n_observables)
        .def_property_readonly("n_parameters", &bngsim::NetworkModel::n_parameters)
        .def_property_readonly("n_functions", &bngsim::NetworkModel::n_functions)
        .def_property_readonly("function_names", &bngsim::NetworkModel::function_names,
                               "Names of the model's functions, in declaration order. Each also "
                               "names a parameter slot holding its evaluated value, which "
                               "``param_is_internal`` flags and ``primary_param_names`` omits "
                               "(issue #227).")
        .def_property_readonly("function_expressions", &bngsim::NetworkModel::function_expressions,
                               "Defining expression of each function, parallel to "
                               "``function_names``. Exists so the issue #333 zero-base "
                               "logarithm guard can test every rate law for a logarithm "
                               "without building the whole ``functional_jacobian_context()``, "
                               "whose function_map runs to tens of thousands of entries on a "
                               "genome-scale model and would be paid on every Model construction.")
        .def_property_readonly(
            "function_eval_expressions", &bngsim::NetworkModel::function_eval_expressions,
            "Per-function evaluation expression, parallel to ``function_names``. Empty where "
            "the value is computed from the declared expression, which is every function the "
            "issue #333 zero-base logarithm guard did not rewrite.")
        .def("set_function_eval_expression", &bngsim::NetworkModel::set_function_eval_expression,
             py::arg("name"), py::arg("expression"),
             "Point a function's VALUE at a different expression and recompile its evaluator "
             "(issue #333), leaving the declared expression — the one that gets differentiated "
             "— untouched. Returns False if no function by that name exists; raises if the "
             "replacement does not compile, leaving the original in place. The one caller is "
             "the zero-base logarithm guard, which rewrites S^n*ln(S) to its limit at S == 0: "
             "the rewrite is symbolic and so lives in Python, while .net models are built "
             "entirely in C++, leaving no build-time seam to apply it at. The two expressions "
             "stay separate because the guarded form carries a state-dependent condition "
             "(S == 0) that the forward-sensitivity path reads as a moving state switch and "
             "refuses (the #52 / #150 machinery), so overwriting the declared law would trade "
             "a NaN at one point for a declined analytic sensitivity RHS over the whole run.")
        .def_property_readonly("n_events", &bngsim::NetworkModel::n_events)
        // Issue #2351: whether an event assignment draws a random number.
        .def_property_readonly("events_draw", &bngsim::NetworkModel::events_draw)
        .def_property_readonly(
            "event_size_jump_compartments",
            [](const bngsim::NetworkModel &self) {
                std::vector<std::string> out;
                out.reserve(self.events().size());
                for (const auto &ev : self.events()) {
                    out.push_back(ev.size_jump_compartment);
                }
                return out;
            },
            "Per event, the compartment whose piecewise assignment-rule size jumps where "
            "the event rescales its concentrations (issue #1054), or '' for an event of the "
            "model's own. n_events counts both.")
        .def_property_readonly(
            "event_assigned_species",
            [](const bngsim::NetworkModel &self) {
                std::vector<int> out;
                for (const auto &ev : self.events()) {
                    for (const auto &asg : ev.assignments) {
                        out.push_back(asg.first);
                    }
                }
                std::sort(out.begin(), out.end());
                out.erase(std::unique(out.begin(), out.end()), out.end());
                return out;
            },
            "Sorted 0-based indices of every species some event assigns (issue #733): "
            "such a species is reset by the event, so its value is not time plus a "
            "constant even where its right-hand side is 1.")
        .def("event_sensitivity_unsupported_reason",
             &bngsim::NetworkModel::event_sensitivity_unsupported_reason,
             pybind11::arg("sens_param_names"),
             pybind11::arg("event_time_compensated") = std::vector<int>{},
             "Return a reason string if any event blocks forward sensitivity "
             "for the given sensitivity-parameter names, else None (GH #212, "
             "issue #49, issue #144). event_time_compensated lists the 0-based "
             "indices of events whose ∂t*/∂p the caller supplies via "
             "SolverOptions.set_event_time_sens, which lifts the "
             "parameter-dependent-trigger refusal for exactly those.")
        .def("events_with_runtime_event_time_sens",
             &bngsim::NetworkModel::events_with_runtime_event_time_sens,
             "0-based indices of the events whose ∂t*/∂p the solver "
             "differentiates at each fire, by the implicit function theorem on "
             "the trigger's residual (issue #144). These are the "
             "state-dependent triggers — `v > 30` and friends — that reduce to "
             "a single relational comparison. The Python guard subtracts them "
             "from its own blocked set, so the core stays the one authority on "
             "which crossings are differentiable.")
        .def(
            "event_trigger_sources",
            [](const bngsim::NetworkModel &self) {
                std::vector<std::string> out;
                out.reserve(self.events().size());
                for (const auto &ev : self.events()) {
                    out.push_back(ev.trigger_source);
                }
                return out;
            },
            "Each event's trigger expression as the loader wrote it, in "
            "events() order (issue #49). The event-time sensitivity detector "
            "differentiates the trigger's threshold symbolically, so it needs "
            "the model's own spelling rather than the evaluator's preprocessed "
            "form.")
        .def(
            "_compiled_expressions",
            [](bngsim::NetworkModel &self) {
                std::vector<std::string> out;
                const auto *exprtk =
                    dynamic_cast<const bngsim::ExprTkEvaluator *>(&self.evaluator());
                if (exprtk != nullptr) {
                    out.reserve(exprtk->n_expressions());
                    for (int i = 0; i < exprtk->n_expressions(); ++i)
                        out.push_back(exprtk->preprocessed_expr(i));
                }
                return out;
            },
            "Every text the model's evaluator has compiled, in the order it compiled them: "
            "what ExprTk read (issue #1921). For the oracle and tests.")
        .def(
            "events_as_written",
            [](bngsim::NetworkModel &self) {
                // The evaluator keeps each compiled expression's text; '' where
                // it is not the ExprTk one, or the expression is not compiled.
                const auto *exprtk =
                    dynamic_cast<const bngsim::ExprTkEvaluator *>(&self.evaluator());
                const auto text = [&](int idx) {
                    return exprtk != nullptr && idx >= 0 ? exprtk->preprocessed_expr(idx)
                                                         : std::string();
                };
                py::list out;
                for (const auto &ev : self.events()) {
                    py::list assignments;
                    for (const auto &[sp, expr] : ev.assignments)
                        assignments.append(py::make_tuple(sp, text(expr)));
                    py::dict d;
                    d["id"] = ev.id;
                    d["trigger"] = ev.trigger_source;
                    d["assignments"] = assignments;
                    d["delay"] = ev.delay;
                    d["delay_expr"] = text(ev.delay_expr_idx);
                    d["priority"] = ev.priority;
                    d["priority_expr"] = text(ev.priority_expr_idx);
                    d["persistent"] = ev.persistent;
                    d["initial_value"] = ev.initial_value;
                    d["use_values_from_trigger_time"] = ev.use_values_from_trigger_time;
                    d["size_jump_compartment"] = ev.size_jump_compartment;
                    out.append(d);
                }
                return out;
            },
            "Each event as the run reads it, in events() order (issue #1244): {id, "
            "trigger (as written), assignments [(0-based species index, value text)], "
            "delay, delay_expr, priority, priority_expr, persistent, initial_value, "
            "use_values_from_trigger_time, size_jump_compartment}. The texts are the evaluator's, "
            "'' where none is "
            "compiled. A schedule that reads a species only events write has its stops "
            "placed from when those events set it.")
        .def_property_readonly("n_discontinuity_triggers",
                               &bngsim::NetworkModel::n_discontinuity_triggers)
        .def(
            "set_pole_guards",
            [](bngsim::NetworkModel &self, const std::vector<PoleGuardSpec> &specs) {
                std::vector<bngsim::PoleGuard> guards;
                guards.reserve(specs.size());
                const auto ops = [](const std::vector<std::tuple<int, int, double>> &program) {
                    std::vector<bngsim::PoleGuardOp> out;
                    out.reserve(program.size());
                    for (const auto &[kind, index, value] : program) {
                        bngsim::PoleGuardOp op;
                        op.kind = kind;
                        op.index = index;
                        op.value = value;
                        out.push_back(op);
                    }
                    return out;
                };
                for (const auto &[numerator, denominator, owner, text, denominator_text, rates] :
                     specs) {
                    bngsim::PoleGuard g;
                    g.numerator = ops(numerator);
                    g.denominator = ops(denominator);
                    g.owner = owner;
                    g.text = text;
                    g.denominator_text = denominator_text;
                    for (const auto &rate : rates)
                        g.rates.push_back(ops(rate));
                    guards.push_back(std::move(g));
                }
                self.set_pole_guards(std::move(guards));
            },
            py::arg("guards"),
            "Set the quotients an ODE run watches for a step across a pole (issue #1339): "
            "one (numerator program, denominator program, owner, text, denominator text, "
            "rate programs) per quotient, each program a list of (kind, index, value) "
            "operations and each rate one of a reaction that reads the quotient, empty for "
            "one that is no program (bngsim._pole_guards). Replaces any set before.")
        .def_property_readonly(
            "pole_guards",
            [](const bngsim::NetworkModel &self) {
                py::list out;
                for (const bngsim::PoleGuard &g : self.pole_guards())
                    out.append(py::make_tuple(g.owner, g.text, g.denominator_text));
                return out;
            },
            "The quotients set_pole_guards set, as (owner, text, denominator text).")
        .def(
            "state_switch_residual",
            [](const bngsim::NetworkModel &self, const std::string &condition_src) {
                std::string why;
                const auto *sw = self.state_switch(condition_src, &why);
                return py::make_tuple(sw != nullptr ? sw->residual_source : std::string(), why);
            },
            py::arg("condition_src"),
            "Resolve one rate-law condition atom as a state switch (issue #150), "
            "returning (residual_source, why_not). A non-empty residual means the "
            "solver can locate this crossing as a root and differentiate dt*/dθ "
            "there, so the saltation jump (f⁻−f⁺)·dt*/dθ WILL be applied and the "
            "condition needs no refusal; an empty one comes with the reason it is "
            "not one — a conjunction, a negation, a comparison one of whose sides "
            "is itself a comparison (its residual would be a difference of two "
            "booleans, a step with no gradient), or a comparison that reads no "
            "live model state. The residual identifies the CROSSING rather than "
            "its spelling, so `X<1`, `X<=1` and `X==1` all return the same string "
            "and callers dedupe on it. An equality is admitted here and refused "
            "by the event-trigger path, which needs a rising edge rather than a "
            "surface (issue #381). This is the one authority: the codegen gate "
            "and the run-time detector both ask it, so neither can classify a "
            "condition the other would not.")
        .def(
            "_state_switch_residual_program",
            [](bngsim::NetworkModel &self, const std::string &condition_src) {
                const auto *sw = self.state_switch(condition_src, nullptr);
                if (sw == nullptr) {
                    return py::make_tuple(std::string(), std::string());
                }
                auto *exprtk = dynamic_cast<bngsim::ExprTkEvaluator *>(&self.evaluator());
                return py::make_tuple(std::string(sw->residual_source),
                                      exprtk != nullptr
                                          ? exprtk->shared_program(sw->residual_expr_idx)
                                          : std::string());
            },
            py::arg("condition_src"),
            "Testing hook (issue #1669): (residual_source, program) for a condition that "
            "state_switch_residual resolves, where program is what was compiled for the "
            "residual with its repeated subexpressions computed once, '' where it was "
            "compiled as written; ('', '') where the condition is no state switch.")
        .def(
            "_state_switch_residual_values",
            [](bngsim::NetworkModel &self, const std::string &condition_src, double t,
               const std::vector<double> &conc) {
                const auto *sw = self.state_switch(condition_src, nullptr);
                if (sw == nullptr) {
                    throw py::value_error("not a state switch: " + condition_src);
                }
                if (static_cast<int>(conc.size()) != self.n_species()) {
                    throw py::value_error("_state_switch_residual_values: expected " +
                                          std::to_string(self.n_species()) + " species");
                }
                auto *exprtk = dynamic_cast<bngsim::ExprTkEvaluator *>(&self.evaluator());
                if (exprtk == nullptr) {
                    throw py::value_error("_state_switch_residual_values: no ExprTk evaluator");
                }
                auto &sp = const_cast<std::vector<bngsim::Species> &>(self.species());
                for (size_t i = 0; i < conc.size(); ++i) {
                    sp[i].concentration = conc[i];
                }
                self.update_observables(conc.data());
                self.evaluate_functions(t);
                // The residual's text compiled as it is (a new expression on
                // each call: a testing hook).
                const int plain = exprtk->compile_preprocessed(sw->residual_source);
                return py::make_tuple(exprtk->evaluate(sw->residual_expr_idx),
                                      exprtk->evaluate(plain));
            },
            py::arg("condition_src"), py::arg("t"), py::arg("conc"),
            "Testing hook (issue #1669): (compiled, as written) values of a state switch's "
            "residual at time t and species concentrations conc, the model synced there "
            "whole: what the run reads, and the residual's text compiled as it is. It "
            "leaves the model's species at conc, and compiles a new expression on each call.")
        .def_property_readonly("load_warnings", &bngsim::NetworkModel::load_warnings)

        // Named lists
        .def_property_readonly("species_names", &bngsim::NetworkModel::species_names)
        .def_property_readonly("observable_names", &bngsim::NetworkModel::observable_names)
        // Issue #2018: the state entries a result reports as species, and the
        // observables it reports, in order, as ResultCore projects them.
        .def_property_readonly("reported_species_indices",
                               [](const bngsim::NetworkModel &self) {
                std::vector<std::size_t> keep = self.reported_species_indices();
                if (keep.empty()) {
                    keep.resize(static_cast<std::size_t>(self.n_species()));
                    for (std::size_t i = 0; i < keep.size(); ++i) {
                        keep[i] = i;
                    }
                }
                return keep;
                               },
                               "Issue #2018: the 0-based state entries a result reports as "
                               "its species columns, in their order.")
        .def_property_readonly("public_observable_indices",
                               [](const bngsim::NetworkModel &self) {
                return bngsim::public_observable_indices(self.observable_names());
                               },
                               "Issue #2018: the 0-based observables a result reports, in "
                               "their order (the internal __bngsim_ ones left out).")

        // Issue #74 — 0-based indices of the write-only accumulator species: a
        // product of some reaction, a reactant of none, read by no other
        // species' derivative, and not a $-fixed boundary condition. These are
        // the species whose constant non-zero derivative puts a floor under
        // ||f(y)||₂/n, i.e. what a steady_state_mask exists to exclude.
        .def("pure_sink_species", &bngsim::NetworkModel::pure_sink_species,
             "0-based indices of write-only accumulator (pure sink) species")

        // Table functions
        .def(
            "add_table_function_file",
            [](bngsim::NetworkModel &self, const std::string &name, const std::string &filepath,
               const std::string &index_name, const std::string &method) {
                try {
                    self.add_table_function(name, filepath, index_name, method);
                } catch (const std::exception &e) {
                    throw py::value_error(e.what());
                }
            },
            py::arg("name"), py::arg("filepath"), py::arg("index_name") = "time",
            py::arg("method") = "", "Add a table function from a .tfun file")

        .def(
            "add_table_function_arrays",
            [](bngsim::NetworkModel &self, const std::string &name, const std::vector<double> &xs,
               const std::vector<double> &ys, const std::string &index_name,
               const std::string &method) {
                try {
                    self.add_table_function(name, xs, ys, index_name, method);
                } catch (const std::exception &e) {
                    throw py::value_error(e.what());
                }
            },
            py::arg("name"), py::arg("xs"), py::arg("ys"), py::arg("index_name") = "time",
            py::arg("method") = "", "Add a table function from arrays")

        .def_property_readonly("n_table_functions", &bngsim::NetworkModel::n_table_functions)
        .def_property_readonly("table_function_names", &bngsim::NetworkModel::table_function_names)
        .def_property_readonly(
            "table_function_tables",
            [](const bngsim::NetworkModel &m) {
                py::list out;
                for (const auto &spec : m.table_function_specs()) {
                    py::dict td;
                    td["name"] = spec.name;
                    td["index_kind"] = spec.index_kind;
                    td["index_param_idx"] = spec.index_param_idx;
                    td["index_obs_idx"] = spec.index_obs_idx;
                    td["index_func_idx"] = spec.index_func_idx;
                    td["method"] = spec.method;
                    td["xs"] = spec.xs;
                    td["ys"] = spec.ys;
                    td["read"] = spec.read;
                    out.append(td);
                }
                return out;
            },
            "Every table function with its table: [{name, index_kind ('time', 'parameter', "
            "'function' or 'observable'), index_param_idx, index_obs_idx, index_func_idx, "
            "method ('linear' or 'step'), xs, ys, read}], in dispatch-id order. A 'parameter' is "
            "a slot no function owns; a table over a model function is 'function' (issue #965). "
            "The knots of a table read on the clock are where its "
            "value (step) or slope (linear) breaks, and Simulator.run stops the integration on "
            "each (issue #709). 'read' is whether an expression of the model calls the table: "
            "true for one its source declares, false for one added after load (issue #772).")
        .def(
            "evaluate_over_times",
            [](const bngsim::NetworkModel &m, const std::string &expression,
               const py::array_t<double, py::array::c_style | py::array::forcecast> &times,
               double shift) {
                const auto t = times.unchecked<1>();
                std::vector<double> at(static_cast<size_t>(t.shape(0)));
                for (py::ssize_t i = 0; i < t.shape(0); ++i) {
                    at[static_cast<size_t>(i)] = t(i);
                }
                const std::vector<double> values = m.evaluate_over_times(expression, at, shift);
                return py::array_t<double>(static_cast<py::ssize_t>(values.size()), values.data());
            },
            py::arg("expression"), py::arg("times"), py::arg("shift") = 0.0,
            "The value of an expression at each of `times`, with the clock set to that time "
            "and everything else as it stands, in the evaluator's own arithmetic. For a text "
            "that reads the clock, parameters and builtins only (a rate law's condition on "
            "time): a function slot, an observable or a species is read at its present value, "
            "not at the time asked. The clock is put back before returning. `shift` is the "
            "value of the variable `bngsim_scan_shift_` meanwhile, for a text written over a "
            "counter as `time() + bngsim_scan_shift_`. Raises if the expression does not "
            "compile.")

        // Conservation laws
        .def_property_readonly(
            "conservation_laws",
            [](const bngsim::NetworkModel &m) {
                const auto &cl = m.conservation_laws();
                py::dict d;
                d["n_laws"] = cl.n_laws;
                d["n_species"] = cl.n_species;
                d["dependent"] = cl.dependent;
                d["independent"] = cl.independent;
                d["constants"] = cl.constants;
                // Convert coefficients to list of lists
                py::list coeffs;
                for (const auto &row : cl.coefficients) {
                    coeffs.append(py::cast(row));
                }
                d["coefficients"] = coeffs;
                return d;
            },
            "Conservation laws detected from stoichiometry matrix")
        .def("conservation_law_members", &bngsim::NetworkModel::conservation_law_members,
             "For each conservation law, the 0-based indices of the species it holds: those "
             "whose coefficient, over the species' volume, is not rounding beside the law's "
             "largest. Issue #758.")
        .def(
            "conservation_law_drift",
            [](bngsim::NetworkModel &m) {
                bngsim::NetworkModel::ConservationLawDrift found;
                {
                    py::gil_scoped_release release;
                    found = m.conservation_law_drift();
                }
                return py::make_tuple(found.law, found.drift, found.size);
            },
            "(law, drift, size): the first conservation law whose total the right-hand side "
            "does not keep, asked at two states off the model's own, with the rate at which "
            "the total moves there and the size of the fluxes through the species it holds. "
            "law is -1 where every law is kept. Issue #758.")

        // Model introspection for code generation
        .def(
            "codegen_data",
            [](const bngsim::NetworkModel &m) {
                codegen_visit::PySink sink;
                return py::dict(codegen_visit::codegen_data(m, sink));
            },
            "Return model data for code generation")
        .def(
            "codegen_key_stream",
            [](const bngsim::NetworkModel &m) {
                codegen_visit::KeySink sink;
                codegen_visit::codegen_data(m, sink);
                codegen_visit::codegen_jacobian_plan(m, sink);
                codegen_visit::functional_jacobian_context(m, sink);
                if (!sink.closed())
                    throw std::logic_error("codegen key stream: a container was left open");
                return py::bytes(sink.out);
            },
            "The bytes the structural codegen cache key hashes for codegen_data() (less "
            "each parameter's value and species' initial_amount), codegen_jacobian_plan() "
            "and functional_jacobian_context(), in that order: what "
            "bngsim._codegen._canon_update writes for them, made from the same walk "
            "(issue #820).")
        .def(
            "codegen_data_key_stream",
            [](const bngsim::NetworkModel &m) {
                codegen_visit::KeySink sink;
                codegen_visit::codegen_data(m, sink);
                if (!sink.closed())
                    throw std::logic_error("codegen key stream: a container was left open");
                return py::bytes(sink.out);
            },
            "The first part of codegen_key_stream() alone, the bytes for codegen_data(): what "
            "a library that reads no Jacobian is keyed on (issue #2371).")

        .def("__repr__", [](const bngsim::NetworkModel &m) {
                std::ostringstream os;
                os << "NetworkModel(species=" << m.n_species() << ", reactions=" << m.n_reactions()
                   << ", observables=" << m.n_observables() << ", parameters=" << m.n_parameters()
                   << ")";
                return os.str();
        });

    // ─── CvodeSimulator ──────────────────────────────────────────────────────
    //
    // GIL is released during sim.run() for parallel-friendly execution.
    // ─── The held engine's plan (issue #2052) ───────────────────────────────
    py::class_<bngsim::HeldFlip>(m, "HeldFlip")
        .def(py::init<>())
        .def(py::init([](int slot, double value, bool in_rhs, std::vector<double> tau,
                         std::vector<double> moves, int rounding) {
                 return bngsim::HeldFlip{slot,    value, in_rhs, std::move(tau), std::move(moves),
                                         rounding};
             }),
             py::arg("slot"), py::arg("value"), py::arg("in_rhs") = true,
             py::arg("tau") = std::vector<double>{}, py::arg("moves") = std::vector<double>{},
             py::arg("rounding") = 0)
        .def_readwrite("slot", &bngsim::HeldFlip::slot)
        .def_readwrite("value", &bngsim::HeldFlip::value)
        .def_readwrite("in_rhs", &bngsim::HeldFlip::in_rhs)
        .def_readwrite("tau", &bngsim::HeldFlip::tau)
        .def_readwrite("moves", &bngsim::HeldFlip::moves)
        .def_readwrite("rounding", &bngsim::HeldFlip::rounding);
    py::class_<bngsim::HeldEventStop>(m, "HeldEventStop")
        .def(py::init<>())
        .def(py::init([](int event_idx, bool touch, bool strict, bool reads_state, bool fires_after,
                         std::vector<double> tau, bool moved_from_crossing) {
                 return bngsim::HeldEventStop{event_idx,          touch,       strict,
                                              reads_state,        fires_after, std::move(tau),
                                              moved_from_crossing};
             }),
             py::arg("event_idx"), py::arg("touch") = false, py::arg("strict") = false,
             py::arg("reads_state") = false, py::arg("fires_after") = false,
             py::arg("tau") = std::vector<double>{}, py::arg("moved_from_crossing") = false)
        .def_readwrite("event_idx", &bngsim::HeldEventStop::event_idx)
        .def_readwrite("touch", &bngsim::HeldEventStop::touch)
        .def_readwrite("strict", &bngsim::HeldEventStop::strict)
        .def_readwrite("reads_state", &bngsim::HeldEventStop::reads_state)
        .def_readwrite("fires_after", &bngsim::HeldEventStop::fires_after)
        .def_readwrite("tau", &bngsim::HeldEventStop::tau)
        .def_readwrite("moved_from_crossing", &bngsim::HeldEventStop::moved_from_crossing)
        .def_readwrite("stays", &bngsim::HeldEventStop::stays)
        .def_readwrite("on_timer", &bngsim::HeldEventStop::on_timer)
        .def_readwrite("past_timer", &bngsim::HeldEventStop::past_timer)
        .def_readwrite("never_holds", &bngsim::HeldEventStop::never_holds);
    py::class_<bngsim::HeldClocks>(m, "HeldClocks")
        .def(py::init<>())
        .def(py::init([](double t_start, std::vector<int> species, std::vector<double> start,
                         std::vector<double> rates) {
                 return bngsim::HeldClocks{t_start, std::move(species), std::move(start),
                                           std::move(rates)};
             }),
             py::arg("t_start"), py::arg("species"), py::arg("start"), py::arg("rates"))
        .def_readwrite("t_start", &bngsim::HeldClocks::t_start)
        .def_readwrite("species", &bngsim::HeldClocks::species)
        .def_readwrite("start", &bngsim::HeldClocks::start)
        .def_readwrite("rates", &bngsim::HeldClocks::rates);
    py::class_<bngsim::HeldInstant>(m, "HeldInstant")
        .def(py::init<>())
        .def(py::init([](double t, std::vector<bngsim::HeldFlip> flips, bool lands_clocks,
                         std::vector<bngsim::HeldEventStop> event_stops,
                         std::vector<bngsim::HeldFlip> row_flips) {
                 return bngsim::HeldInstant{t, std::move(flips), lands_clocks,
                                            std::move(event_stops), std::move(row_flips)};
             }),
             py::arg("t"), py::arg("flips"), py::arg("lands_clocks") = false,
             py::arg("event_stops") = std::vector<bngsim::HeldEventStop>{},
             py::arg("row_flips") = std::vector<bngsim::HeldFlip>{})
        .def_readwrite("t", &bngsim::HeldInstant::t)
        .def_readwrite("flips", &bngsim::HeldInstant::flips)
        .def_readwrite("lands_clocks", &bngsim::HeldInstant::lands_clocks)
        .def_readwrite("event_stops", &bngsim::HeldInstant::event_stops)
        .def_readwrite("row_flips", &bngsim::HeldInstant::row_flips);
    py::enum_<bngsim::HeldSurfaceKind>(m, "HeldSurfaceKind")
        .value("Zero", bngsim::HeldSurfaceKind::Zero)
        .value("Floor", bngsim::HeldSurfaceKind::Floor)
        .value("Ceil", bngsim::HeldSurfaceKind::Ceil)
        .value("Trunc", bngsim::HeldSurfaceKind::Trunc)
        .value("HalfIntegers", bngsim::HeldSurfaceKind::HalfIntegers)
        .value("Knots", bngsim::HeldSurfaceKind::Knots);
    py::enum_<bngsim::HeldHolds>(m, "HeldHolds")
        .value("Gt", bngsim::HeldHolds::Gt)
        .value("Ge", bngsim::HeldHolds::Ge)
        .value("Eq", bngsim::HeldHolds::Eq)
        .value("Ne", bngsim::HeldHolds::Ne)
        .value("Sgn", bngsim::HeldHolds::Sgn);
    py::class_<bngsim::HeldPartial>(m, "HeldPartial")
        .def(py::init<>())
        .def(py::init([](int species, std::string expr) {
                 return bngsim::HeldPartial{species, std::move(expr)};
             }),
             py::arg("species"), py::arg("expr"))
        .def_readwrite("species", &bngsim::HeldPartial::species)
        .def_readwrite("expr", &bngsim::HeldPartial::expr);
    py::class_<bngsim::HeldParamPartial>(m, "HeldParamPartial")
        .def(py::init<>())
        .def(py::init([](int column, std::string expr) {
                 return bngsim::HeldParamPartial{column, std::move(expr)};
             }),
             py::arg("column"), py::arg("expr"))
        .def_readwrite("column", &bngsim::HeldParamPartial::column)
        .def_readwrite("expr", &bngsim::HeldParamPartial::expr);
    py::class_<bngsim::HeldRootSlot>(m, "HeldRootSlot")
        .def(py::init<>())
        .def_readwrite("slot", &bngsim::HeldRootSlot::slot)
        .def_readwrite("switch_id", &bngsim::HeldRootSlot::switch_id)
        .def_readwrite("in_rhs", &bngsim::HeldRootSlot::in_rhs)
        .def_readwrite("is_jump", &bngsim::HeldRootSlot::is_jump)
        .def_readwrite("sign", &bngsim::HeldRootSlot::sign)
        .def_readwrite("holds", &bngsim::HeldRootSlot::holds)
        .def_readwrite("surface_kind", &bngsim::HeldRootSlot::surface_kind)
        .def_readwrite("is_rint", &bngsim::HeldRootSlot::is_rint)
        .def_readwrite("roundn_scale_expr", &bngsim::HeldRootSlot::roundn_scale_expr)
        .def_readwrite("knots", &bngsim::HeldRootSlot::knots)
        .def_readwrite("affects", &bngsim::HeldRootSlot::affects);
    py::class_<bngsim::HeldRoot>(m, "HeldRoot")
        .def(py::init<>())
        .def_readwrite("residual_expr", &bngsim::HeldRoot::residual_expr)
        .def_readwrite("gt_expr", &bngsim::HeldRoot::gt_expr)
        .def_readwrite("gx", &bngsim::HeldRoot::gx)
        .def_readwrite("gp", &bngsim::HeldRoot::gp)
        .def_readwrite("surface_kind", &bngsim::HeldRoot::surface_kind)
        .def_readwrite("knots", &bngsim::HeldRoot::knots)
        .def_readwrite("slots", &bngsim::HeldRoot::slots)
        .def_readwrite("reads_slots", &bngsim::HeldRoot::reads_slots)
        .def_readwrite("reads_state", &bngsim::HeldRoot::reads_state)
        .def_readwrite("has_jump", &bngsim::HeldRoot::has_jump)
        .def_readwrite("fades", &bngsim::HeldRoot::fades)
        .def_readwrite("grad_complete", &bngsim::HeldRoot::grad_complete)
        .def_readwrite("gp_complete", &bngsim::HeldRoot::gp_complete);
    py::class_<bngsim::HeldDependent>(m, "HeldDependent")
        .def(py::init<>())
        .def(py::init([](int slot, bool in_rhs, std::string probe_expr) {
                 return bngsim::HeldDependent{slot, in_rhs, std::move(probe_expr)};
             }),
             py::arg("slot"), py::arg("in_rhs"), py::arg("probe_expr"))
        .def_readwrite("slot", &bngsim::HeldDependent::slot)
        .def_readwrite("in_rhs", &bngsim::HeldDependent::in_rhs)
        .def_readwrite("probe_expr", &bngsim::HeldDependent::probe_expr);
    py::class_<bngsim::HeldRefusal>(m, "HeldRefusal")
        .def(py::init<>())
        .def_readwrite("switch_id", &bngsim::HeldRefusal::switch_id)
        .def_readwrite("slot", &bngsim::HeldRefusal::slot)
        .def_readwrite("side", &bngsim::HeldRefusal::side)
        .def_readwrite("on_surface", &bngsim::HeldRefusal::on_surface)
        .def_readwrite("holds", &bngsim::HeldRefusal::holds)
        .def_readwrite("residual_expr", &bngsim::HeldRefusal::residual_expr)
        .def_readwrite("owner", &bngsim::HeldRefusal::owner)
        .def_readwrite("op_text", &bngsim::HeldRefusal::op_text);
    py::class_<bngsim::HeldComparison>(m, "HeldComparison")
        .def(py::init<>())
        .def_readwrite("text", &bngsim::HeldComparison::text)
        .def_readwrite("residual_expr", &bngsim::HeldComparison::residual_expr)
        .def_readwrite("gt_expr", &bngsim::HeldComparison::gt_expr)
        .def_readwrite("gx", &bngsim::HeldComparison::gx)
        .def_readwrite("holds_below", &bngsim::HeldComparison::holds_below)
        .def_readwrite("holds_on", &bngsim::HeldComparison::holds_on)
        .def_readwrite("holds_above", &bngsim::HeldComparison::holds_above);
    py::class_<bngsim::HeldEventRoot>(m, "HeldEventRoot")
        .def(py::init<>())
        .def_readwrite("event_idx", &bngsim::HeldEventRoot::event_idx)
        .def_readwrite("residual_expr", &bngsim::HeldEventRoot::residual_expr)
        .def_readwrite("gt_expr", &bngsim::HeldEventRoot::gt_expr)
        .def_readwrite("gx", &bngsim::HeldEventRoot::gx)
        .def_readwrite("gp", &bngsim::HeldEventRoot::gp)
        .def_readwrite("has_residual", &bngsim::HeldEventRoot::has_residual)
        .def_readwrite("has_steps", &bngsim::HeldEventRoot::has_steps)
        .def_readwrite("comparisons", &bngsim::HeldEventRoot::comparisons)
        .def_readwrite("around", &bngsim::HeldEventRoot::around)
        .def_readwrite("reads_state", &bngsim::HeldEventRoot::reads_state)
        .def_readwrite("grad_complete", &bngsim::HeldEventRoot::grad_complete)
        .def_readwrite("gp_complete", &bngsim::HeldEventRoot::gp_complete)
        .def_readwrite("is_equality", &bngsim::HeldEventRoot::is_equality);
    py::class_<bngsim::HeldEventMeta>(m, "HeldEventMeta")
        .def(py::init<>())
        .def_readwrite("moves_schedule", &bngsim::HeldEventMeta::moves_schedule)
        .def_readwrite("is_scheduled", &bngsim::HeldEventMeta::is_scheduled)
        .def_readwrite("moved_slots", &bngsim::HeldEventMeta::moved_slots)
        .def_readwrite("clocks", &bngsim::HeldEventMeta::clocks)
        .def_readwrite("moved_triggers", &bngsim::HeldEventMeta::moved_triggers)
        .def_readwrite("holds_on_threshold", &bngsim::HeldEventMeta::holds_on_threshold)
        .def_readwrite("gives_back", &bngsim::HeldEventMeta::gives_back);
    py::class_<bngsim::HeldEventRead>(m, "HeldEventRead")
        .def(py::init<>())
        .def_readwrite("residual_expr", &bngsim::HeldEventRead::residual_expr)
        .def_readwrite("gt_expr", &bngsim::HeldEventRead::gt_expr)
        .def_readwrite("gx", &bngsim::HeldEventRead::gx)
        .def_readwrite("root", &bngsim::HeldEventRead::root)
        .def_readwrite("events", &bngsim::HeldEventRead::events)
        .def_readwrite("triggers", &bngsim::HeldEventRead::triggers)
        .def_readwrite("gates", &bngsim::HeldEventRead::gates)
        .def_readwrite("is_read_again", &bngsim::HeldEventRead::is_read_again)
        .def_readwrite("has_fixed_rest", &bngsim::HeldEventRead::has_fixed_rest);
    py::class_<bngsim::HeldTimer>(m, "HeldTimer")
        .def(py::init([](int event_idx, std::string trigger, std::vector<std::string> times,
                         std::vector<bool> strict) {
                 return bngsim::HeldTimer{event_idx, std::move(trigger), std::move(times),
                                          std::move(strict)};
             }),
             py::arg("event_idx"), py::arg("trigger"), py::arg("times"), py::arg("strict"))
        .def_readonly("event_idx", &bngsim::HeldTimer::event_idx)
        .def_readonly("trigger", &bngsim::HeldTimer::trigger)
        .def_readonly("times", &bngsim::HeldTimer::times)
        .def_readonly("strict", &bngsim::HeldTimer::strict);
    py::class_<bngsim::HeldRescheduleResult>(m, "HeldRescheduleResult")
        .def(py::init<>())
        .def_readwrite("immediate_flips", &bngsim::HeldRescheduleResult::immediate_flips)
        .def_readwrite("whole", &bngsim::HeldRescheduleResult::whole)
        .def_readwrite("gone", &bngsim::HeldRescheduleResult::gone)
        .def_readwrite("instants", &bngsim::HeldRescheduleResult::instants)
        .def_readwrite("clocks", &bngsim::HeldRescheduleResult::clocks)
        .def_readwrite("row_flips", &bngsim::HeldRescheduleResult::row_flips)
        .def_readwrite("stops", &bngsim::HeldRescheduleResult::stops)
        .def_readwrite("same_stops", &bngsim::HeldRescheduleResult::same_stops)
        .def_readwrite("may_place_timers", &bngsim::HeldRescheduleResult::may_place_timers)
        .def_readwrite("start_jumps", &bngsim::HeldRescheduleResult::start_jumps)
        .def_readwrite("start_triggers", &bngsim::HeldRescheduleResult::start_triggers);
    py::class_<bngsim::HeldPlan>(m, "HeldPlan")
        .def(py::init<>())
        .def_readwrite("branches", &bngsim::HeldPlan::branches)
        .def_readwrite("start_row_flips", &bngsim::HeldPlan::start_row_flips)
        .def_readwrite("start_jumps", &bngsim::HeldPlan::start_jumps)
        .def_readwrite("start_triggers", &bngsim::HeldPlan::start_triggers)
        .def_readwrite("goes_on", &bngsim::HeldPlan::goes_on)
        .def_readwrite("start_over", &bngsim::HeldPlan::start_over)
        .def_readwrite("t_end", &bngsim::HeldPlan::t_end)
        .def_readwrite("instants", &bngsim::HeldPlan::instants)
        .def_readwrite("clocks", &bngsim::HeldPlan::clocks)
        .def_readwrite("stops", &bngsim::HeldPlan::stops)
        .def_readwrite("start_species", &bngsim::HeldPlan::start_species)
        .def_readwrite("start_rows", &bngsim::HeldPlan::start_rows)
        .def_readwrite("roots", &bngsim::HeldPlan::roots)
        .def_readwrite("dependents", &bngsim::HeldPlan::dependents)
        .def_readwrite("at_rows", &bngsim::HeldPlan::at_rows)
        .def_readwrite("refusals", &bngsim::HeldPlan::refusals)
        .def_readwrite("flow_scales", &bngsim::HeldPlan::flow_scales)
        .def_readwrite("event_roots", &bngsim::HeldPlan::event_roots)
        .def_readwrite("event_meta", &bngsim::HeldPlan::event_meta)
        .def_readwrite("event_reads", &bngsim::HeldPlan::event_reads)
        .def_readwrite("timers", &bngsim::HeldPlan::timers)
        .def_readwrite("check_timers", &bngsim::HeldPlan::check_timers)
        .def_readwrite("elapsed", &bngsim::HeldPlan::elapsed);

    // --- SmoothTerm (internal): bngsim._smooth_terms ---
    py::class_<bngsim::SmoothTerm>(
        m, "_SmoothTerm",
        "A smooth function of the time, read over whole stretches of it at once. Internal.")
        .def(
            py::init([](const std::vector<std::tuple<std::string, double, std::vector<int>>> &ops) {
                std::vector<bngsim::SmoothTerm::Op> read;
                for (const auto &[what, value, reads] : ops) {
                    read.push_back({what, value, reads});
                }
                return bngsim::SmoothTerm(read);
            }),
            py::arg("ops"),
            "Each operation as (what, value, reads) after those it reads, the term last: the time "
            "('t'), a constant ('value'), or a function of the operations at the places reads.")
        .def_static("functions", &bngsim::SmoothTerm::functions,
                    "The names of the functions a term can hold.")
        .def("constants", &bngsim::SmoothTerm::constants,
             "The value of each operation that does not read the time, and NaN for one that does.")
        .def("at", &bngsim::SmoothTerm::at, py::arg("t"), "The term's value at a time.")
        .def("off", &bngsim::SmoothTerm::off, py::arg("lo"), py::arg("hi"),
             "How far the term can be, at most, from the line between its values at the ends of a "
             "stretch.")
        .def(
            "read",
            [](const bngsim::SmoothTerm &term, double a, double b, bool repeats) {
                const auto reading = [&] {
                    py::gil_scoped_release release;
                    return term.read(a, b, repeats);
                }();
                std::vector<std::pair<double, double>> moves;
                for (const auto &move : reading.moves) {
                    moves.emplace_back(move.left, move.half_way);
                }
                return std::make_tuple(moves, reading.stretches, reading.unread);
            },
            py::arg("a"), py::arg("b"), py::arg("repeats"),
            "The term's moves from a to b, each as when it left and when it was half way; in how "
            "many stretches the term was read; and how many were left unread. repeats: b - a is "
            "a period, and the moves are those of the next one.");

    // --- LoadedLibrary (internal) ---
    // Registered before SteadyStateOptions, whose codegen_library is one: pybind11
    // writes a signature when it binds a member, and a class it does not know yet
    // goes in under its C++ name, which the stub generator cannot read.
    py::class_<bngsim::LoadedLibrary, std::shared_ptr<bngsim::LoadedLibrary>>(
        m, "_LoadedLibrary",
        "A compiled model library loaded from a path and kept loaded while this object lives, "
        "for SteadyStateOptions.codegen_library (issue #2225). Internal.")
        .def(py::init<const std::string &>(), py::arg("path"),
             py::call_guard<py::gil_scoped_release>(),
             "Load the library at path. Raises RuntimeError when it does not load.")
        .def_readonly("path", &bngsim::LoadedLibrary::path)
        .def_static(
            "loads", []() { return bngsim::LoadedLibrary::loads.load(); },
            "How many libraries this process has loaded this way, for the tests.")
        .def_static(
            "releases", []() { return bngsim::LoadedLibrary::releases.load(); },
            "How many of those it has let go of, for the tests.");

    // --- SteadyStateOptions ---
    py::class_<bngsim::SteadyStateOptions>(m, "SteadyStateOptions")
        .def(py::init<>())
        .def_readwrite("tol", &bngsim::SteadyStateOptions::tol)
        // Issue #1001 — what `converged` asks: "residual" or "scaled".
        .def_readwrite("criterion", &bngsim::SteadyStateOptions::criterion)
        .def_readwrite("max_time", &bngsim::SteadyStateOptions::max_time)
        // Issue #524 — "newton" from the given state, no burst, stability reported.
        .def_readwrite("newton_burst", &bngsim::SteadyStateOptions::newton_burst)
        // Issue #1191 — the burst-free solve without its stability certificate.
        .def_readwrite("certify_root", &bngsim::SteadyStateOptions::certify_root)
        // Issue #1191 — certify the given state as the root, with no Newton step.
        .def_readwrite("certify_start", &bngsim::SteadyStateOptions::certify_start)
        .def_readwrite("rtol", &bngsim::SteadyStateOptions::rtol)
        .def_readwrite("atol", &bngsim::SteadyStateOptions::atol)
        // Issue #196 — per-species absolute tolerance for the march. Empty
        // keeps the scalar `atol` above.
        .def_readwrite("atol_vec", &bngsim::SteadyStateOptions::atol_vec)
        // Issue #213 — decades below `atol_vec` the march keeps resolving a
        // species relatively. 0 (the default) is off.
        .def_readwrite("atol_track_decades", &bngsim::SteadyStateOptions::atol_track_decades)
        .def_readwrite("max_steps", &bngsim::SteadyStateOptions::max_steps)
        .def_readwrite("method", &bngsim::SteadyStateOptions::method)
        .def_readwrite("jacobian", &bngsim::SteadyStateOptions::jacobian)
        // Issue #128 — the same dense/sparse overrides SolverOptions carries,
        // read by the same rule, so steady_state() routes where run() routes.
        .def_readwrite("force_dense_linear_solver",
                       &bngsim::SteadyStateOptions::force_dense_linear_solver)
        .def_readwrite("force_sparse_linear_solver",
                       &bngsim::SteadyStateOptions::force_sparse_linear_solver)
        .def_readwrite("klu_ordering", &bngsim::SteadyStateOptions::klu_ordering)
        .def_readwrite("codegen_so_path", &bngsim::SteadyStateOptions::codegen_so_path)
        // Issue #2225 — the library at codegen_so_path, kept loaded by the caller.
        // std::optional, so the generated stub says it may be None, as it may.
        .def_property(
            "codegen_library",
            [](const bngsim::SteadyStateOptions &self)
                -> std::optional<std::shared_ptr<bngsim::LoadedLibrary>> {
                if (!self.codegen_library)
                    return std::nullopt;
                return std::const_pointer_cast<bngsim::LoadedLibrary>(self.codegen_library);
            },
            [](bngsim::SteadyStateOptions &self,
               std::optional<std::shared_ptr<bngsim::LoadedLibrary>> lib) {
                self.codegen_library = lib ? std::move(*lib) : nullptr;
            })
        .def_readwrite("codegen_c_source", &bngsim::SteadyStateOptions::codegen_c_source)
        .def_readwrite("sensitivity_params", &bngsim::SteadyStateOptions::sensitivity_params)
        .def(
            "set_ic_param_sens",
            [](bngsim::SteadyStateOptions &self,
               const std::vector<std::tuple<int, int, double>> &triples) {
                self.ic_param_sens.clear();
                self.ic_param_sens.reserve(triples.size());
                for (const auto &t : triples) {
                    self.ic_param_sens.push_back({std::get<0>(t), std::get<1>(t), std::get<2>(t)});
                }
            },
            py::arg("triples"),
            "Set the initial-condition seeds dx_i(0)/dp as (species_idx0, param_idx0, "
            "coefficient) triples, as SolverOptions.set_ic_param_sens does for a time "
            "course. A conserved total moves with them (issue #704).")
        .def_readwrite("steady_state_mask", &bngsim::SteadyStateOptions::steady_state_mask)
        .def_readwrite("state_switch_conditions",
                       &bngsim::SteadyStateOptions::state_switch_conditions,
                       "Rate-law conditions over model state the march roots, so a "
                       "window on the approach is not stepped over (issue #904).");

    // --- SteadyStateResult ---
    py::class_<bngsim::SteadyStateResult>(m, "SteadyStateResultCore")
        .def(py::init<>())
        .def_readonly("concentrations", &bngsim::SteadyStateResult::concentrations)
        .def_readonly("species_names", &bngsim::SteadyStateResult::species_names)
        .def_readonly("residual", &bngsim::SteadyStateResult::residual)
        .def_readonly("newton_distance", &bngsim::SteadyStateResult::newton_distance)
        .def_readonly("continued_run_distance", &bngsim::SteadyStateResult::continued_run_distance)
        .def_readonly("criterion", &bngsim::SteadyStateResult::criterion)
        .def_readonly("method_used", &bngsim::SteadyStateResult::method_used)
        .def_readonly("converged", &bngsim::SteadyStateResult::converged)
        .def_readonly("n_steps", &bngsim::SteadyStateResult::n_steps)
        .def_readonly("n_rhs_evals", &bngsim::SteadyStateResult::n_rhs_evals)
        // Issue #74 — what the convergence test covered and why it failed.
        .def_readonly("n_residual_species", &bngsim::SteadyStateResult::n_residual_species)
        .def_readonly("excluded_species", &bngsim::SteadyStateResult::excluded_species)
        .def_readonly("unconverged_pure_sinks", &bngsim::SteadyStateResult::unconverged_pure_sinks)
        // Issue #78 — can the system rest on the returned root, and how many
        // candidate roots were discarded because it cannot.
        .def_readonly("root_stability", &bngsim::SteadyStateResult::root_stability)
        .def_readonly("n_unstable_roots_rejected",
                      &bngsim::SteadyStateResult::n_unstable_roots_rejected)
        // Issue #523 — the spectrum the certificate read the verdict off, as a
        // complex128 ndarray (n_unknowns,); empty when it did not compute one.
        .def_property_readonly(
            "eigenvalues",
            [](const bngsim::SteadyStateResult &r) {
                const auto n = static_cast<py::ssize_t>(r.eigenvalues.size());
                py::array_t<std::complex<double>> out(n);
                auto o = out.mutable_unchecked<1>();
                for (py::ssize_t i = 0; i < n; ++i)
                    o(i) = r.eigenvalues[static_cast<size_t>(i)];
                return out;
            },
            "Eigenvalues of the Jacobian restricted to the species the Newton polish "
            "solved for, sorted by descending real part (issue #523). Empty when the "
            "certificate did not compute a spectrum: an integration result, or a "
            "root it declined on (more than 512 unknowns, a solver failure).")
        .def_readonly("n_sens_params", &bngsim::SteadyStateResult::n_sens_params)
        .def_readonly("sens_param_names", &bngsim::SteadyStateResult::sens_param_names)
        // Issue #63 — which numerical path actually ran, so a caller can tell an
        // interpreted solve from a compiled one and a closed-form dY_ss/dp from
        // a finite-differenced one.
        .def_readonly("rhs_backend", &bngsim::SteadyStateResult::rhs_backend)
        // Issue #127 — which Newton matrix the march and the polish factored,
        // reported on every solve (not just a sensitivity one).
        .def_readonly("solver_jacobian_source", &bngsim::SteadyStateResult::solver_jacobian_source)
        .def_readonly("solver_jacobian_retried",
                      &bngsim::SteadyStateResult::solver_jacobian_retried)
        // Issue #2441 — whether the solve returned ended on a hard failure of
        // the integrator, not at max_time.
        .def_readonly("integrator_failed", &bngsim::SteadyStateResult::integrator_failed)
        // Issue #128 — "klu" / "dense" / "lapack-dense" for the march's Newton
        // matrix; the only outward sign of the routing, which changes the cost
        // and not the answer.
        .def_readonly("linear_solver", &bngsim::SteadyStateResult::linear_solver)
        .def_readonly("klu_ordering", &bngsim::SteadyStateResult::klu_ordering)
        .def_readonly("sens_jacobian_source", &bngsim::SteadyStateResult::sens_jacobian_source)
        .def_readonly("sens_dfdp_source", &bngsim::SteadyStateResult::sens_dfdp_source)
        // Issues #75, #1002 — "codegen" / "partial" / "none": how much of the
        // d(func)/dp block the compiled chain rule answered (the rest is NaN).
        .def_readonly("sens_output_source", &bngsim::SteadyStateResult::sens_output_source)
        .def_readonly("sens_output_evaluated", &bngsim::SteadyStateResult::sens_output_evaluated)
        .def_readonly("sens_jacobian_rcond", &bngsim::SteadyStateResult::sens_jacobian_rcond)
        // Issue #995 — whether the steady state is an isolated root of the
        // system dY_ss/dp was solved on, and the returned state on it.
        .def_readonly("sens_root_determinant_ratio",
                      &bngsim::SteadyStateResult::sens_root_determinant_ratio)
        .def_readonly("sens_root_condition", &bngsim::SteadyStateResult::sens_root_condition)
        .def_readonly("sens_root_column_shift", &bngsim::SteadyStateResult::sens_root_column_shift)
        .def_readonly("sens_root_determinant_species",
                      &bngsim::SteadyStateResult::sens_root_determinant_species)
        .def_readonly("sens_root_condition_species",
                      &bngsim::SteadyStateResult::sens_root_condition_species)
        .def_readonly("sens_root_column_param", &bngsim::SteadyStateResult::sens_root_column_param)
        .def_readonly("sens_root_relaxation", &bngsim::SteadyStateResult::sens_root_relaxation)
        .def_readonly("sens_root_relaxation_param",
                      &bngsim::SteadyStateResult::sens_root_relaxation_param)
        .def_readonly("sens_root_pivot_share", &bngsim::SteadyStateResult::sens_root_pivot_share)
        .def_readonly("sens_root_hold_drift", &bngsim::SteadyStateResult::sens_root_hold_drift)
        .def_readonly("sens_root_hold_shift", &bngsim::SteadyStateResult::sens_root_hold_shift)
        .def_readonly("sens_root_hold_param", &bngsim::SteadyStateResult::sens_root_hold_param)
        .def_readonly("sens_root_newton_steps", &bngsim::SteadyStateResult::sens_root_newton_steps)
        .def_readonly("sens_root_state_shift", &bngsim::SteadyStateResult::sens_root_state_shift)
        .def_readonly("sens_root_state_species",
                      &bngsim::SteadyStateResult::sens_root_state_species)
        .def_readonly("sens_root_hold_steps", &bngsim::SteadyStateResult::sens_root_hold_steps)
        .def_readonly("sens_species_scale", &bngsim::SteadyStateResult::sens_species_scale)
        .def_readonly("sens_root_hold_time", &bngsim::SteadyStateResult::sens_root_hold_time)
        .def_readonly("sens_root_growth_rate", &bngsim::SteadyStateResult::sens_root_growth_rate)
        .def_readonly("sens_root_spectral_radius",
                      &bngsim::SteadyStateResult::sens_root_spectral_radius)
        .def_readonly("sens_root_pivot_species",
                      &bngsim::SteadyStateResult::sens_root_pivot_species)
        .def_readonly("sens_root_hold_species", &bngsim::SteadyStateResult::sens_root_hold_species)
        .def_readonly("sens_mask_held_species", &bngsim::SteadyStateResult::sens_mask_held_species)
        .def_readonly("sens_mask_reader_species",
                      &bngsim::SteadyStateResult::sens_mask_reader_species)
        .def_readonly("n_state_switch_roots", &bngsim::SteadyStateResult::n_state_switch_roots)
        .def_readonly("state_switch_roots_dropped",
                      &bngsim::SteadyStateResult::state_switch_roots_dropped)
        .def_readonly("sens_fd_own_step_species",
                      &bngsim::SteadyStateResult::sens_fd_own_step_species)
        .def_readonly("sens_fd_half_step_species",
                      &bngsim::SteadyStateResult::sens_fd_half_step_species)
        .def_readonly("sens_fd_disagree_species",
                      &bngsim::SteadyStateResult::sens_fd_disagree_species)
        .def_readonly("sens_fd_disagree_param", &bngsim::SteadyStateResult::sens_fd_disagree_param)
        .def_readonly("sens_fd_floored", &bngsim::SteadyStateResult::sens_fd_floored)
        .def_readonly("sens_fd_own_step", &bngsim::SteadyStateResult::sens_fd_own_step)
        .def_readonly("sens_fd_half_step", &bngsim::SteadyStateResult::sens_fd_half_step)
        .def_readonly("sens_tie_species", &bngsim::SteadyStateResult::sens_tie_species)
        .def_readonly("sens_tie_param", &bngsim::SteadyStateResult::sens_tie_param)
        .def_readonly("sens_tie_value", &bngsim::SteadyStateResult::sens_tie_value)
        .def_readonly("sens_tie_above", &bngsim::SteadyStateResult::sens_tie_above)
        .def_readonly("sens_tie_below", &bngsim::SteadyStateResult::sens_tie_below)
        .def_readonly("sens_tie_jump", &bngsim::SteadyStateResult::sens_tie_jump)
        .def_readonly("sens_held_species", &bngsim::SteadyStateResult::sens_held_species)
        .def_readonly("sens_held_before", &bngsim::SteadyStateResult::sens_held_before)
        .def_readonly("sens_held_after", &bngsim::SteadyStateResult::sens_held_after)
        .def_property_readonly(
            "sensitivity_data",
            [](const bngsim::SteadyStateResult &r) {
                int ns = static_cast<int>(r.concentrations.size());
                int np = r.n_sens_params;
                if (np == 0 || r.sensitivity.empty()) {
                    return py::array_t<double>(py::array::ShapeContainer{0, 0});
                }
                auto *vec = new std::vector<double>(r.sensitivity);
                auto capsule =
                    py::capsule(vec, [](void *p) { delete static_cast<std::vector<double> *>(p); });
                return py::array_t<double>({ns, np},
                                           {static_cast<py::ssize_t>(np * sizeof(double)),
                                            static_cast<py::ssize_t>(sizeof(double))},
                                           vec->data(), capsule);
            })
        // GH #12 — observable/expression output sensitivities at steady state.
        // Both blocks are recorded per RAW observable / function. ``observable_*``
        // leave out bngsim's internal ``__bngsim_`` observables (a legacy .net
        // Sat/Hill law's rewrite, issues #61 and #2239), as a run's Result does;
        // ``expression_*`` filter the auto-generated _rateLawN rows and the
        // internal functions (mirroring Result.expression_names /
        // .expression_sensitivity_data), and ``raw_expression_*`` keep them.
        .def_property_readonly("observable_names",
                               [](const bngsim::SteadyStateResult &r) {
                                   std::vector<std::string> filtered;
                                   for (size_t i :
                                        bngsim::public_observable_indices(r.observable_names)) {
                                       filtered.push_back(r.observable_names[i]);
                                   }
                                   return filtered;
                               })
        .def_property_readonly("observable_sensitivity_data",
                               [](const bngsim::SteadyStateResult &r) {
                                   return matrix_to_ndarray_2d_rows(
                                       r.observable_sensitivity, r.n_sens_params,
                                       bngsim::public_observable_indices(r.observable_names));
                               })
        .def_property_readonly("expression_names",
                               [](const bngsim::SteadyStateResult &r) {
                                   const auto keep = user_function_indices(r.function_names);
                                   std::vector<std::string> filtered;
                                   filtered.reserve(keep.size());
                                   for (size_t i : keep) {
                                       filtered.push_back(r.function_names[i]);
                                   }
                                   return filtered;
                               })
        .def_property_readonly("expression_sensitivity_data",
                               [](const bngsim::SteadyStateResult &r) {
                                   return matrix_to_ndarray_2d_rows(
                                       r.function_sensitivity, r.n_sens_params,
                                       user_function_indices(r.function_names));
                               })
        // Which species with no dY_ss/dp row each expression's derivative read
        // (-1 for none), filtered as ``expression_names`` is so the two stay
        // index-parallel.
        .def_property_readonly("expression_sens_missing_species",
                               [](const bngsim::SteadyStateResult &r) {
                                   std::vector<int> filtered;
                                   if (r.function_sens_missing_species.empty()) {
                                       return filtered;
                                   }
                                   for (size_t i : user_function_indices(r.function_names)) {
                                       filtered.push_back(r.function_sens_missing_species[i]);
                                   }
                                   return filtered;
                               })
        // Whether each expression's row was left NaN because its dual-number
        // derivative depends on the side (issue #1330), filtered as
        // ``expression_names`` is.
        .def_property_readonly("expression_sens_tied",
                               [](const bngsim::SteadyStateResult &r) {
                                   std::vector<bool> filtered;
                                   if (r.function_sens_tied.empty()) {
                                       return filtered;
                                   }
                                   for (size_t i : user_function_indices(r.function_names)) {
                                       filtered.push_back(r.function_sens_tied[i] != 0);
                                   }
                                   return filtered;
                               })
        .def_readonly("raw_expression_names", &bngsim::SteadyStateResult::function_names)
        .def_property_readonly("raw_expression_sensitivity_data",
                               [](const bngsim::SteadyStateResult &r) {
                                   return matrix_to_ndarray_2d(r.function_sensitivity,
                                                               r.n_sens_params);
                               })
        // Issue #247 — observable / function VALUES at the returned state, on
        // every solve. ``observable_values`` and ``expression_values`` filter by
        // the same rules ``observable_names`` and ``expression_names`` do, so
        // each pair stays index-parallel; ``raw_expression_values`` keeps them.
        .def_property_readonly("observable_values",
                               [](const bngsim::SteadyStateResult &r) {
                                   std::vector<double> filtered;
                                   for (size_t i :
                                        bngsim::public_observable_indices(r.observable_names)) {
                                       if (i < r.observable_values.size()) {
                                           filtered.push_back(r.observable_values[i]);
                                       }
                                   }
                                   return filtered;
                               })
        .def_property_readonly("expression_values",
                               [](const bngsim::SteadyStateResult &r) {
                                   const auto keep = user_function_indices(r.function_names);
                                   std::vector<double> filtered;
                                   filtered.reserve(keep.size());
                                   for (size_t i : keep) {
                                       if (i < r.function_values.size()) {
                                           filtered.push_back(r.function_values[i]);
                                       }
                                   }
                                   return filtered;
                               })
        .def_readonly("raw_expression_values", &bngsim::SteadyStateResult::function_values);

    py::class_<bngsim::CvodeSimulator>(m, "CvodeSimulator")
        .def(py::init<bngsim::NetworkModel &>(), py::arg("model"),
             py::keep_alive<1, 2>(), // simulator keeps model alive
             "Create an ODE (CVODE) simulator for the given model")
        .def(
            "run",
            [](bngsim::CvodeSimulator &self, const bngsim::TimeSpec &times,
               const bngsim::SolverOptions &opts) {
                // Release GIL during simulation
                bngsim::Result result;
                {
                    py::gil_scoped_release release;
                    result = self.run(times, opts);
                }
                return result;
            },
            py::arg("times"), py::arg("opts") = bngsim::SolverOptions{},
            "Run ODE simulation (releases GIL)")
        // Issue #2052: a run on the held engine, of a held copy, by its plan.
        .def(
            "run_held",
            [](bngsim::CvodeSimulator &self, const bngsim::TimeSpec &times,
               const bngsim::SolverOptions &opts, const bngsim::HeldPlan &plan,
               py::object reschedule) {
                bngsim::Result result;
                if (reschedule.is_none()) {
                    py::gil_scoped_release release;
                    result = self.run_held(times, opts, plan);
                } else {
                    bngsim::HeldPlan local_plan = plan;
                    PyObject *cb_ptr = reschedule.ptr();
                    local_plan.reschedule_fn =
                        [cb_ptr](double t_now, double t_end, const std::vector<double> &state,
                                 const std::vector<double> &sens,
                                 const std::vector<int> &fired_events, bool with_future,
                                 const std::vector<int> &placed) -> bngsim::HeldRescheduleResult {
                        py::gil_scoped_acquire acquire;
                        py::object ret = py::reinterpret_borrow<py::object>(cb_ptr)(
                            t_now, t_end, state, sens, fired_events, with_future, placed);
                        return ret.cast<bngsim::HeldRescheduleResult>();
                    };
                    py::gil_scoped_release release;
                    result = self.run_held(times, opts, local_plan);
                }
                return result;
            },
            py::arg("times"), py::arg("opts"), py::arg("plan"), py::arg("reschedule") = py::none(),
            "Run a held copy on the held engine by its plan (releases GIL)")
        // Issue #2058: find_steady_state() on the held engine. `written` is the model the copy was
        // made from, and `plan_from(state, t_end)` works out the plan of a run from a state.
        .def(
            "steady_state_held",
            [](bngsim::CvodeSimulator &self, const bngsim::SteadyStateOptions &opts,
               const bngsim::NetworkModel &written, const py::function &plan_from) {
                bngsim::SteadyStateOptions held = opts;
                held.written_model = &written;
                const PyObject *cb_ptr = plan_from.ptr();
                const auto plan = [cb_ptr](const std::vector<double> &state, double t_end) {
                    py::gil_scoped_acquire acquire;
                    const py::object ret = py::reinterpret_borrow<py::object>(
                        const_cast<PyObject *>(cb_ptr))(state, t_end);
                    return std::make_shared<const bngsim::HeldPlan>(
                        ret.cast<const bngsim::HeldPlan &>());
                };
                bngsim::SteadyStateResult result;
                {
                    py::gil_scoped_release release;
                    result = self.steady_state_held(held, plan);
                }
                return result;
            },
            py::arg("opts"), py::arg("written"), py::arg("plan_from"),
            "Find the steady state of a held copy on the held engine (releases GIL)")
        .def("set_tolerances",
             py::overload_cast<double, double>(&bngsim::CvodeSimulator::set_tolerances),
             py::arg("rtol"), py::arg("atol"))
        // Issue #196 — per-species absolute tolerances. Declared after the
        // scalar so pybind11 tries that one first: a float would otherwise be
        // convertible to a one-element vector on the second pass, and a
        // one-species model would silently take the vector overload.
        .def("set_tolerances",
             py::overload_cast<double, const std::vector<double> &>(
                 &bngsim::CvodeSimulator::set_tolerances),
             py::arg("rtol"), py::arg("atol"))
        .def("set_max_steps", &bngsim::CvodeSimulator::set_max_steps, py::arg("max_steps"))
        // Issue #1837: for a run that raised, whose Result is never returned.
        .def("last_run_roundoff_steps", &bngsim::CvodeSimulator::last_run_roundoff_steps,
             "The steps the last run() took where t + h == t, the first row it recorded "
             "after one (-1 for none), and the spacing of the doubles there.")
        // Issue #1826: carried by Simulator across intervene() and restore().
        .def(
            "trajectory_clamp_kept",
            [](const bngsim::CvodeSimulator &self) {
                const std::vector<char> kept = self.trajectory_clamp_kept();
                return py::bytes(kept.data(), kept.size());
            },
            "What the non-finite retry put back on the trajectory the last run that "
            "returned left, one byte per species, for a run that continues it.")
        .def(
            "set_trajectory_clamp_kept",
            [](bngsim::CvodeSimulator &self, const py::bytes &kept) {
                const std::string s = kept;
                self.set_trajectory_clamp_kept(std::vector<char>(s.begin(), s.end()));
            },
            py::arg("kept"), "Hand a rebuilt simulator the marks trajectory_clamp_kept() returned.")
        .def("forget_pivot_order", &bngsim::CvodeSimulator::forget_pivot_order,
             "The next run factorizes its Newton matrix from the beginning, as a new "
             "simulator's first run does.");

    // ─── SsaSimulator ────────────────────────────────────────────────────────
    py::class_<bngsim::SsaSimulator>(m, "SsaSimulator")
        .def(py::init<bngsim::NetworkModel &>(), py::arg("model"), py::keep_alive<1, 2>(),
             "Create a stochastic simulator (SSA/PSA) for the given model")
        .def("set_record_reaction_stats", &bngsim::SsaSimulator::set_record_reaction_stats,
             py::arg("enabled"),
             "GH #616: record each reaction's cumulative firing count and integrated "
             "propensity at every output time (Result.reaction_firing_counts / "
             "reaction_propensity_integrals). Exact SSA only; run_psa ignores it. Off by "
             "default, and enabling it changes no trajectory.")
        .def(
            "run",
            [](bngsim::SsaSimulator &self, const bngsim::TimeSpec &times, uint64_t seed,
               double timeout_seconds, py::object stop, std::vector<int> stop_species_columns,
               std::vector<int> stop_observable_columns, std::optional<std::int64_t> max_sim_steps,
               std::optional<std::string> stop_if,
               std::optional<std::int64_t> output_step_interval) {
                const bngsim::StopCheck check =
                    make_stop_check(std::move(stop), std::move(stop_species_columns),
                                    std::move(stop_observable_columns));
                // Release GIL during simulation
                bngsim::Result result;
                {
                    py::gil_scoped_release release;
                    result = self.run(times, seed, timeout_seconds, check, max_sim_steps, stop_if,
                                      output_step_interval);
                }
                return result;
            },
            py::arg("times"), py::arg("seed") = 42, py::arg("timeout_seconds") = 0.0,
            py::arg("stop") = py::none(), py::arg("stop_species_columns") = std::vector<int>(),
            py::arg("stop_observable_columns") = std::vector<int>(),
            py::arg("max_sim_steps") = py::none(), py::arg("stop_if") = py::none(),
            py::arg("output_step_interval") = py::none(),
            "Run exact SSA simulation with deterministic seed (releases GIL). "
            "timeout_seconds > 0 enables a wall-clock budget; on overrun, "
            "raises bngsim.SimulationTimeout. stop (issue #2018), when given, is "
            "called as stop(row, t, species, observables, at_root) at each row "
            "recorded, with the stop_species_columns of the state and the "
            "stop_observable_columns of the observables; where it returns True "
            "the run ends at that row. max_sim_steps (issue #2352), when given, caps "
            "the reactions the run fires: the run that reaches it ends at that firing, "
            "with one more row at the firing's time, and ssa_diagnostics.ended_by reads "
            "'max_sim_steps'. It must be 1 or more, and cannot be given with stop. "
            "stop_if (issue #2352), when given, is an expression over the model's "
            "observables, parameters, functions and time(), asked once before the first "
            "firing and then after each firing: where it holds (a value that is not zero, "
            "a NaN included) the run ends there, at its start with the first row alone or "
            "at the firing with one more row at its time, and ssa_diagnostics.ended_by "
            "reads 'stop_if'. It cannot be given with stop. output_step_interval (issue "
            "#2352), when given as N, has the run write a row every N firings, counted from "
            "its start, at that firing's time with the state after it, among the rows at "
            "the grid's times; the firing a cap or a stop_if ends the run at has that "
            "end's row alone, and ssa_diagnostics.n_output_step_rows counts the rows. It "
            "must be 1 or more, and cannot be given with stop.")
        .def(
            "run_psa",
            [](bngsim::SsaSimulator &self, const bngsim::TimeSpec &times, uint64_t seed,
               double poplevel, double timeout_seconds, py::object stop,
               std::vector<int> stop_species_columns, std::vector<int> stop_observable_columns,
               std::optional<std::int64_t> max_sim_steps, std::optional<std::string> stop_if,
               std::optional<std::int64_t> output_step_interval) {
                const bngsim::StopCheck check =
                    make_stop_check(std::move(stop), std::move(stop_species_columns),
                                    std::move(stop_observable_columns));
                // Release GIL during simulation
                bngsim::Result result;
                {
                    py::gil_scoped_release release;
                    result = self.run_psa(times, seed, poplevel, timeout_seconds, check,
                                          max_sim_steps, stop_if, output_step_interval);
                }
                return result;
            },
            py::arg("times"), py::arg("seed") = 42, py::arg("poplevel") = 100.0,
            py::arg("timeout_seconds") = 0.0, py::arg("stop") = py::none(),
            py::arg("stop_species_columns") = std::vector<int>(),
            py::arg("stop_observable_columns") = std::vector<int>(),
            py::arg("max_sim_steps") = py::none(), py::arg("stop_if") = py::none(),
            py::arg("output_step_interval") = py::none(),
            "Run PSA (Partial Scaling Algorithm) simulation.\n"
            "Lin, Feng, Hlavacek, J. Chem. Phys. 150, 244101 (2019).\n"
            "poplevel = N_c (critical population size, must be > 1). Releases GIL. "
            "timeout_seconds > 0 enables a wall-clock budget; on overrun, "
            "raises bngsim.SimulationTimeout. stop, stop_species_columns, "
            "stop_observable_columns, max_sim_steps, stop_if and output_step_interval as "
            "for run(); a firing is a scaled firing.")
        .def("check_stop_if", &bngsim::SsaSimulator::check_stop_if, py::arg("stop_if"),
             "Issue #2352: raise ValueError for a stop_if that run() would refuse for its "
             "text (blank, or not an expression of the model), and compile it otherwise.")
        .def("set_propensity_library", &bngsim::SsaSimulator::set_propensity_library,
             py::arg("so_path"),
             "GH #190: supply a cc-compiled value-specialized propensity .so "
             "(symbol bngsim_ssa_propensities). When set and the model is "
             "recompute-all eligible (pure mass-action exact SSA, no events, small "
             "nr), the run takes the RR-style recompute-all + flat-scan loop by "
             "default. No-op for ineligible models; '' clears it.")
        .def("set_codegen", &bngsim::SsaSimulator::set_codegen, py::arg("enabled"),
             "Issue #1213: whether compiled propensities are allowed. False is the "
             "caller's codegen=False and acts as BNGSIM_SSA_NO_CODEGEN: the run takes "
             "the interpreted path, a MIR build's in-process JIT included.")
        .def("set_breakpoints", &bngsim::SsaSimulator::set_breakpoints, py::arg("times"),
             "Issue #719: times at which a time-dependent rate may jump. The "
             "continuous (time-dependent) loop never steps across one. Applies to "
             "every later run; [] clears it.")
        .def("set_piecewise_constant_functions",
             &bngsim::SsaSimulator::set_piecewise_constant_functions, py::arg("names"),
             "Functions, by name, constant in time between the breakpoints: a rate that "
             "reads the clock only through them is held constant and re-read at each "
             "breakpoint. Applies to every later run; [] clears it.")
        .def("set_piecewise_constant_triggers",
             &bngsim::SsaSimulator::set_piecewise_constant_triggers, py::arg("events"),
             py::arg("stops") = std::vector<double>{}, py::arg("placed") = std::vector<int>{},
             "Events, by index, whose trigger's own text reads the clock only inside "
             "comparisons of the clock with a threshold that reads none. One that also "
             "reads no state is read ahead of the loop and not before every firing. "
             "stops: every time one of their conditions changes, before two a few "
             "doubles apart are folded into one breakpoint. "
             "placed: those of the events whose every threshold is itself one of the "
             "stops; where every trigger read ahead is one, the reading goes as far as "
             "the next stop, and elsewhere no further than a thousandth of the run. "
             "Applies to every later run; [] clears it.")
        .def("held_triggers", &bngsim::SsaSimulator::held_triggers,
             "The events whose trigger the last run read ahead of the loop, if it passed "
             "any window on that reading; none otherwise.")
        .def("held_trigger_reads", &bngsim::SsaSimulator::held_trigger_reads,
             "How many times the last run read those triggers ahead of the loop.")
        .def("rate_table_size", &bngsim::SsaSimulator::rate_table_size,
             "How many reactions the last run took from its table of plain mass-action "
             "rates, and not from their records; 0 for a run that used none.");

    // ─── NfsimSimulator (conditional on BNGSIM_HAS_NFSIM) ────────────────────
    //
    // Wraps the C++ NfsimSimulator for in-process rule-based stochastic
    // simulation from BNG XML files. GIL is released during simulation.
#ifdef BNGSIM_HAS_NFSIM
    py::class_<bngsim::NfsimSimulator>(m, "NfsimSimulator")
        .def(py::init<const std::string &>(), py::arg("xml_path"),
             "Create an NFsim simulator from a BNG XML file path")
        .def(
            "run",
            [](bngsim::NfsimSimulator &self, const bngsim::TimeSpec &times, uint64_t seed,
               double timeout_seconds) {
                // Release GIL during simulation
                bngsim::Result result;
                {
                    py::gil_scoped_release release;
                    result = self.run(times, seed, timeout_seconds);
                }
                return result;
            },
            py::arg("times"), py::arg("seed") = 42, py::arg("timeout_seconds") = 0.0,
            "Run NFsim simulation with deterministic seed (releases GIL). "
            "timeout_seconds > 0 enables a wall-clock budget checked between "
            "output points; on overrun, raises bngsim.SimulationTimeout.")
        .def("set_param", &bngsim::NfsimSimulator::set_param, py::arg("name"), py::arg("value"),
             "Set a parameter override (applied before each run)")
        .def("clear_param_overrides", &bngsim::NfsimSimulator::clear_param_overrides,
             "Clear all parameter overrides")
        .def(
            "rounded_seed_amounts",
            [](const bngsim::NfsimSimulator &self) {
                py::list out;
                for (const auto &seed : self.rounded_seed_amounts()) {
                    out.append(
                        py::make_tuple(seed.species, seed.amount, seed.count, seed.set_by_caller));
                }
                return out;
            },
            "The seed species the last run() or initialize() started at a whole count because "
            "their amounts were not whole numbers, as (species, amount, count, set_by_caller) "
            "in the XML's order; empty before the first of either (issue #1954).")
        .def("set_species_amounts", &bngsim::NfsimSimulator::set_species_amounts,
             py::arg("amounts"),
             "Seed amounts for the next run by <Species id=>, replacing any set before")
        .def("set_molecule_limit", &bngsim::NfsimSimulator::set_molecule_limit, py::arg("limit"),
             "Set global molecule limit (default: INT_MAX, no artificial limit)")
        .def("set_connectivity", &bngsim::NfsimSimulator::set_connectivity, py::arg("enabled"),
             "Enable or disable NFsim connectivity inference at XML initialization")
        .def("set_nfsim_v1143_compat", &bngsim::NfsimSimulator::set_nfsim_v1143_compat,
             py::arg("enabled"), "Enable or disable NFsim v1.14.3 selector compatibility mode")
        .def("set_block_same_complex_binding",
             &bngsim::NfsimSimulator::set_block_same_complex_binding, py::arg("enabled"),
             "Block same-complex binding (NFsim CLI -bscb). Default: false.")
        .def("set_traversal_limit", &bngsim::NfsimSimulator::set_traversal_limit, py::arg("limit"),
             "Set the universal traversal limit (NFsim CLI -utl N). Negative = the limit "
             "NFsim's command line sets without -utl (automatic_traversal_limit()).")
        .def(
            "automatic_traversal_limit",
            [](bngsim::NfsimSimulator &self) {
                py::gil_scoped_release release;
                return self.automatic_traversal_limit();
            },
            "The traversal limit NFsim's command line sets for this model without -utl: one "
            "more than the molecules in its largest pattern, or None (no limit) where a rule "
            "or Molecules observable joins molecules with '.' and no bond, a rule moves a "
            "whole complex, or the model has no pattern. Such a '.' or move in a rule whose rate "
            "parameter is 0 at the load counts here, where the command line drops the rule, "
            "since set_param can switch it on. Loads the XML the first time unless a run or "
            "session has.")
        .def(
            "check_traversal_limit",
            [](bngsim::NfsimSimulator &self) {
                py::gil_scoped_release release;
                self.check_traversal_limit();
            },
            "Raise UsageError if a load of the model refuses the limit set_traversal_limit() "
            "set: a limit below automatic_traversal_limit(), or any where NFsim looks at whole "
            "complexes. Loads the XML as automatic_traversal_limit() does.")
        .def("_set_traversal_limit_unchecked",
             &bngsim::NfsimSimulator::set_traversal_limit_unchecked, py::arg("limit"),
             "For tests: set_traversal_limit(limit) with no refusal, to show what a refused "
             "limit does to a run. set_traversal_limit() restores the check.")
        .def_property_readonly("xml_path", &bngsim::NfsimSimulator::xml_path,
                               "Path to the XML file")
        // ── Session API (stateful, multi-action workflows) ──────────────
        .def(
            "initialize",
            [](bngsim::NfsimSimulator &self, uint64_t seed) {
                py::gil_scoped_release release;
                self.initialize(seed);
            },
            py::arg("seed") = 42, "Initialize a simulation session (parse XML, seed RNG, prepare)")
        .def(
            "step_to",
            [](bngsim::NfsimSimulator &self, double time) {
                py::gil_scoped_release release;
                self.step_to(time);
            },
            py::arg("time"), "Advance simulation to target time (no output, state preserved)")
        .def(
            "simulate",
            [](bngsim::NfsimSimulator &self, double t_start, double t_end, int n_points,
               double timeout_seconds, bool relative_time,
               const std::vector<double> &sample_times) {
                bngsim::Result result;
                {
                    py::gil_scoped_release release;
                    result = self.simulate(t_start, t_end, n_points, timeout_seconds, relative_time,
                                           sample_times);
                }
                return result;
            },
            py::arg("t_start"), py::arg("t_end"), py::arg("n_points"),
            py::arg("timeout_seconds") = 0.0, py::arg("relative_time") = false,
            py::arg("sample_times") = std::vector<double>{},
            "Simulate from t_start to t_end, capturing n_points snapshots. "
            "timeout_seconds > 0 enables a wall-clock budget checked between "
            "output points; on overrun, raises bngsim.SimulationTimeout and the "
            "session must be destroyed before reuse. "
            "relative_time=true offsets the returned time axis to start at 0 "
            "(matching BNG2.pl simulate_nf convention) without changing the "
            "internal NFsim clock. "
            "sample_times (non-empty) overrides the uniform grid: the result is "
            "labelled with exactly those sorted absolute times and the live "
            "clock advances by their span from the current session time.")
        .def("add_molecules", &bngsim::NfsimSimulator::add_molecules, py::arg("molecule_type_name"),
             py::arg("count"), "Add count molecules of named type in default (unbound) state")
        .def("get_molecule_count", &bngsim::NfsimSimulator::get_molecule_count,
             py::arg("molecule_type_name"), "Get current molecule count for named type")
        .def("get_species_count", &bngsim::NfsimSimulator::get_species_count, py::arg("pattern"),
             "Get current count for an exact single-molecule BNGL species pattern")
        .def("add_species", &bngsim::NfsimSimulator::add_species, py::arg("pattern"),
             py::arg("count"), "Add count exact single-molecule BNGL species instances")
        .def("remove_species", &bngsim::NfsimSimulator::remove_species, py::arg("pattern"),
             py::arg("count"), "Remove count exact single-molecule BNGL species instances")
        .def("set_species_count", &bngsim::NfsimSimulator::set_species_count, py::arg("pattern"),
             py::arg("count"), "Set count for an exact single-molecule BNGL species pattern")
        .def("get_observable_names", &bngsim::NfsimSimulator::get_observable_names,
             "Get observable names (session must be active)")
        .def("get_observable_values", &bngsim::NfsimSimulator::get_observable_values,
             "Get current observable values (session must be active)")
        .def("get_parameter", &bngsim::NfsimSimulator::get_parameter, py::arg("name"),
             "Get a parameter value by name (session must be active)")
        .def(
            "evaluate_expression",
            [](const bngsim::NfsimSimulator &self, const std::string &expr,
               const std::unordered_map<std::string, double> &extra) {
                return self.evaluate_expression(expr, extra);
            },
            py::arg("expr"), py::arg("extra") = std::unordered_map<std::string, double>{},
            "Evaluate a BNG expression with current overrides (and optional extra bindings)")
        .def("has_session", &bngsim::NfsimSimulator::has_session,
             "Whether a session is currently active")
        .def("save_species", &bngsim::NfsimSimulator::save_species, py::arg("path"),
             "Write the live System's molecular species to a BNG-format .species file")
        .def("save_concentrations", &bngsim::NfsimSimulator::save_concentrations,
             py::arg("label") = "",
             "Snapshot the live System's molecular state into the named slot 'label' "
             "for later in-process restore (BNG saveConcentrations()). Each label owns "
             "its own snapshot; '' is the default/unlabeled slot.")
        .def("restore_concentrations", &bngsim::NfsimSimulator::restore_concentrations,
             py::arg("label") = "",
             "Restore the molecular state captured by save_concentrations() into slot "
             "'label' (BNG resetConcentrations()). Raises if none saved under 'label'.")
        .def("has_saved_concentrations", &bngsim::NfsimSimulator::has_saved_concentrations,
             py::arg("label") = "",
             "Whether a save_concentrations() snapshot is available to restore under 'label'")
        .def("saved_concentration_labels", &bngsim::NfsimSimulator::saved_concentration_labels,
             "Sorted names of currently-held save_concentrations() slots ('' = default)")
        .def("destroy_session", &bngsim::NfsimSimulator::destroy_session,
             "Destroy the current session, freeing the NFsim System");

    m.attr("HAS_NFSIM") = true;
#else
    m.attr("HAS_NFSIM") = false;
#endif

    // ─── RuleMonkeySimulator (conditional on BNGSIM_HAS_RULEMONKEY) ─────────
    //
    // Wraps the C++ RuleMonkeySimulator for in-process exact network-free
    // simulation from BNG XML files. GIL is released during simulation.
#ifdef BNGSIM_HAS_RULEMONKEY
    py::class_<bngsim::RuleMonkeySimulator>(m, "RuleMonkeySimulator")
        .def(py::init<const std::string &>(), py::arg("xml_path"),
             "Create a RuleMonkey simulator from a BNG XML file path")
        .def(
            "run",
            [](bngsim::RuleMonkeySimulator &self, const bngsim::TimeSpec &times, uint64_t seed,
               double timeout_seconds) {
                bngsim::Result result;
                {
                    py::gil_scoped_release release;
                    result = self.run(times, seed, timeout_seconds);
                }
                return result;
            },
            py::arg("times"), py::arg("seed") = 42, py::arg("timeout_seconds") = 0.0,
            "Run RuleMonkey simulation with deterministic seed (releases GIL). "
            "timeout_seconds > 0 enables a wall-clock budget polled by upstream "
            "every ~1024 SSA events; on overrun, raises bngsim.SimulationTimeout.")
        .def("set_param", &bngsim::RuleMonkeySimulator::set_param, py::arg("name"),
             py::arg("value"), "Set a parameter override")
        .def("set_params", &bngsim::RuleMonkeySimulator::set_params, py::arg("values"),
             "Set several parameter overrides as one change: the derived parameters are "
             "checked once, on the result, and a refusal sets nothing")
        .def("clear_param_overrides", &bngsim::RuleMonkeySimulator::clear_param_overrides,
             "Clear all parameter overrides")
        .def(
            "rounded_seed_amounts",
            [](const bngsim::RuleMonkeySimulator &self) {
                py::list out;
                for (const auto &seed : self.rounded_seed_amounts()) {
                    out.append(
                        py::make_tuple(seed.species, seed.amount, seed.count, seed.set_by_caller));
                }
                return out;
            },
            "The seed species the next run() or initialize() starts at a whole count because "
            "their amounts are not whole numbers, as (species, amount, count, set_by_caller) "
            "in the XML's order, under the parameters and amounts set so far (issue #1954).")
        .def(
            "seed_amounts",
            [](const bngsim::RuleMonkeySimulator &self) {
                py::dict out;
                for (const auto &[id, amount] : self.seed_amounts()) {
                    out[py::str(id)] = amount;
                }
                return out;
            },
            "The amount each seed species starts the next run() or initialize() at, by "
            "<Species id=>, in the XML's order, under the parameters and amounts set so far: a "
            "whole count where it was rounded. A fixed ($) species is held at the same amount "
            "(issue #2193).")
        .def("set_species_amounts", &bngsim::RuleMonkeySimulator::set_species_amounts,
             py::arg("amounts"),
             "Seed amounts for the next run by <Species id=>, replacing any set before")
        .def("set_molecule_limit", &bngsim::RuleMonkeySimulator::set_molecule_limit,
             py::arg("limit"), "Set global molecule limit")
        .def("set_reads_clock", &bngsim::RuleMonkeySimulator::set_reads_clock, py::arg("enabled"),
             "Whether the model reads the clock (default true): one-shot runs then run on "
             "the model's clock, else on time elapsed since t_start")
        .def_property_readonly("xml_path", &bngsim::RuleMonkeySimulator::xml_path,
                               "Path to the XML file")
        .def("unsupported_warnings", &bngsim::RuleMonkeySimulator::unsupported_warnings,
             "RuleMonkey's warning-level load diagnostics, each 'element: feature'")
        // ── Session API (stateful, multi-action workflows) ──────────────
        .def(
            "initialize",
            [](bngsim::RuleMonkeySimulator &self, uint64_t seed, double t_start) {
                py::gil_scoped_release release;
                self.initialize(seed, t_start);
            },
            py::arg("seed") = 42, py::arg("t_start") = 0.0,
            "Initialize a simulation session with the seed state at t_start on the "
            "model's clock")
        .def(
            "step_to",
            [](bngsim::RuleMonkeySimulator &self, double time, double timeout_seconds) {
                py::gil_scoped_release release;
                self.step_to(time, timeout_seconds);
            },
            py::arg("time"), py::arg("timeout_seconds") = 0.0,
            "Advance simulation to target time without returning output. "
            "timeout_seconds > 0 enables a wall-clock budget; on overrun, "
            "raises bngsim.SimulationTimeout.")
        .def(
            "simulate",
            [](bngsim::RuleMonkeySimulator &self, double t_start, double t_end, int n_points,
               double timeout_seconds, const std::vector<double> &sample_times) {
                bngsim::Result result;
                {
                    py::gil_scoped_release release;
                    result = self.simulate(t_start, t_end, n_points, timeout_seconds, sample_times);
                }
                return result;
            },
            py::arg("t_start"), py::arg("t_end"), py::arg("n_points"),
            py::arg("timeout_seconds") = 0.0, py::arg("sample_times") = std::vector<double>{},
            "Simulate from t_start to t_end, capturing n_points snapshots. "
            "timeout_seconds > 0 enables a wall-clock budget polled by upstream "
            "every ~1024 SSA events; on overrun, raises bngsim.SimulationTimeout "
            "and the session must be destroyed before reuse. "
            "sample_times (non-empty) overrides the uniform grid: the result is "
            "labelled with exactly those sorted absolute times and the live "
            "session advances by their span from the current session time.")
        .def("add_molecules", &bngsim::RuleMonkeySimulator::add_molecules,
             py::arg("molecule_type_name"), py::arg("count"),
             "Add count molecules of named type in default (unbound) state")
        .def("get_molecule_count", &bngsim::RuleMonkeySimulator::get_molecule_count,
             py::arg("molecule_type_name"), "Get current molecule count for named type")
        .def("get_observable_names", &bngsim::RuleMonkeySimulator::get_observable_names,
             "Get observable names")
        .def("get_observable_values", &bngsim::RuleMonkeySimulator::get_observable_values,
             "Get current observable values")
        .def("get_parameter", &bngsim::RuleMonkeySimulator::get_parameter, py::arg("name"),
             "Get a parameter value by name")
        .def("has_session", &bngsim::RuleMonkeySimulator::has_session,
             "Whether a session is currently active")
        .def("current_time", &bngsim::RuleMonkeySimulator::current_time,
             "Get the active session current time")
        .def("destroy_session", &bngsim::RuleMonkeySimulator::destroy_session,
             "Destroy the current session")
        .def("save_state", &bngsim::RuleMonkeySimulator::save_state, py::arg("path"),
             "Save the active session state")
        .def("load_state", &bngsim::RuleMonkeySimulator::load_state, py::arg("path"),
             "Load a session state")
        // ── Exact-species queries & mutations + expression eval ─────────
        .def("get_species_count", &bngsim::RuleMonkeySimulator::get_species_count,
             py::arg("pattern"),
             "Get current count for an exact, fully-specified BNGL species pattern")
        .def("add_species", &bngsim::RuleMonkeySimulator::add_species, py::arg("pattern"),
             py::arg("count"), "Add count exact BNGL species instances")
        .def("remove_species", &bngsim::RuleMonkeySimulator::remove_species, py::arg("pattern"),
             py::arg("count"), "Remove count exact BNGL species instances")
        .def("set_species_count", &bngsim::RuleMonkeySimulator::set_species_count,
             py::arg("pattern"), py::arg("count"),
             "Set count for an exact BNGL species pattern (adds/removes the diff)")
        .def("save_species", &bngsim::RuleMonkeySimulator::save_species, py::arg("path"),
             "Write the live pool to a BNG-format .species file (readNFspecies-compatible)")
        .def(
            "evaluate_expression",
            [](bngsim::RuleMonkeySimulator &self, const std::string &expr,
               const std::unordered_map<std::string, double> &extra) {
                return self.evaluate_expression(expr, extra);
            },
            py::arg("expr"), py::arg("extra") = std::unordered_map<std::string, double>{},
            "Evaluate a BNG expression against the active session (optional extra bindings)");

    m.attr("HAS_RULEMONKEY") = true;
#else
    m.attr("HAS_RULEMONKEY") = false;
#endif

    // ─── KLU sparse linear solver availability (GH #209) ──────────────────────
    // True when this extension was built with SuiteSparse/KLU (BNGSIM_HAS_KLU),
    // so the ODE backend can route large/sparse models to the KLU direct solver
    // instead of the dense O(N^3) fallback. Surfaced to Python so downstream
    // tools (PyBNF, PyBioNetGen) and bngsim.capabilities() can detect a
    // dense-only install programmatically rather than discovering it on a
    // multi-hour genome-scale run. Mirrors codegen_jacobian_plan()["has_klu"].
#ifdef BNGSIM_HAS_KLU
    m.attr("HAS_KLU") = true;
#else
    m.attr("HAS_KLU") = false;
#endif

    // True when this extension embeds the vendored MIR micro-JIT codegen backend
    // (BNGSIM_ENABLE_MIR=ON, GH #78). When true, setting BNGSIM_CODEGEN_JIT=mir
    // routes the code-generated ODE RHS through an in-process c2mir + MIR_gen JIT
    // instead of shelling out to `cc` + dlopen — a compiler-free codegen path.
    // Surfaced so tests and downstream tools can gate the JIT path (and its
    // cc-equivalence check) on whether the backend was actually compiled in.
#ifdef BNGSIM_HAS_MIR
    m.attr("HAS_MIR") = true;
#else
    m.attr("HAS_MIR") = false;
#endif

    // Issue #1215: MIR ended the process when it ran out of memory or address
    // space; MirJit now raises. This fails one allocation or code mapping of a
    // compile (a fail_mapping refuses the reservation too, so that there are
    // mappings to fail), so a test can fail each in turn.
    //
    // Internal — the leading underscore is the contract.
    m.def(
        "_mir_jit_compile",
        [](const std::string &source, long long fail_allocation, long long fail_mapping,
           int fail_mapping_errno) -> std::pair<long long, long long> {
#ifdef BNGSIM_HAS_MIR
            namespace detail = bngsim::detail;
            struct Reset {
                ~Reset() {
                    detail::mir_test_hooks = false;
                    detail::mir_failing_allocation = -1;
                    detail::mir_failing_mapping = -1;
                    detail::mir_failing_mapping_errno = ENOMEM;
                }
            } reset;
            detail::mir_test_hooks = true;
            detail::mir_allocation_count = 0;
            detail::mir_mapping_count = 0;
            detail::mir_failing_allocation = fail_allocation;
            detail::mir_failing_mapping = fail_mapping;
            detail::mir_failing_mapping_errno = fail_mapping_errno;
            {
                // Compiled without Python's lock, so another thread (a bngsim
                // command's --deadline watchdog, issue #2016) runs during a
                // long compile; MirJit calls no Python.
                py::gil_scoped_release unlocked;
                bngsim::MirJit jit(source);
            }
            return {detail::mir_allocation_count, detail::mir_mapping_count};
#else
            (void)fail_allocation;
            (void)fail_mapping;
            (void)fail_mapping_errno;
            py::gil_scoped_release unlocked;
            bngsim::MirJit jit(source); // throws: this build has no MIR
            return {0, 0};
#endif
        },
        py::arg("source"), py::arg("fail_allocation") = -1, py::arg("fail_mapping") = -1,
        py::arg("fail_mapping_errno") = ENOMEM,
        "MIR-compile a generated C source as if the C heap ran out at MIR's allocation number "
        "fail_allocation, or its code mapping number fail_mapping were refused with errno "
        "fail_mapping_errno (both counted from 0; -1 fails none), and return how many allocations "
        "and code mappings MIR made. A failure raises MirJit's RuntimeError (issue #1215). "
        "Internal.");

    // Issue #1575: a MirJit that a test keeps alive while it calls the compiled
    // code by address (ctypes), at the MIR optimization level the test names.
    // On a build without MIR the constructor raises.
    //
    // Internal — the leading underscore is the contract.
    py::class_<bngsim::MirJit>(m, "_MirJit")
        .def(py::init([](const std::string &source, int opt_level) {
                 return std::make_unique<bngsim::MirJit>(source, opt_level);
             }),
             py::arg("source"), py::arg("opt_level") = -1,
             "MIR-compile a C source at MIR optimization level opt_level (0-3; -1 picks it by "
             "source size, as the codegen path does). A failure raises MirJit's RuntimeError. "
             "Internal.")
        .def(
            "address",
            [](const bngsim::MirJit &self, const std::string &name) {
                return reinterpret_cast<std::uintptr_t>(self.try_symbol<void *>(name));
            },
            py::arg("name"),
            "The address of the compiled function `name`, or 0 if the source defines none. It "
            "stays valid while this object lives. Internal.");

    // Issue #2190: the process-wide cache of MIR builds that the ODE, steady-state
    // and SSA paths share. _mir_jit_cached compiles a source into it (or finds it
    // there) and leaves it there for the run that follows, as the MIR fallback's
    // check compile does; fail_allocation fails one of the compile's allocations,
    // as _mir_jit_compile's does, so a test can reach the retry that frees the
    // unused modules.
    //
    // Internal — the leading underscore is the contract.
    m.def(
        "_mir_jit_cached",
        [](const std::string &source, long long fail_allocation) {
#ifdef BNGSIM_HAS_MIR
            namespace detail = bngsim::detail;
            struct Reset {
                ~Reset() {
                    detail::mir_test_hooks = false;
                    detail::mir_failing_allocation = -1;
                }
            } reset;
            if (fail_allocation >= 0) {
                detail::mir_test_hooks = true;
                detail::mir_allocation_count = 0;
                detail::mir_mapping_count = 0;
                detail::mir_failing_allocation = fail_allocation;
            }
#else
            (void)fail_allocation;
#endif
            py::gil_scoped_release unlocked;
            (void)bngsim::MirJitCache::get(source);
        },
        py::arg("source"), py::arg("fail_allocation") = -1,
        "MIR-compile a generated C source into the process-wide cache of MIR builds, or find it "
        "there, and keep it there for the runs that follow (issue #2190). fail_allocation fails "
        "that allocation of the compile, counted from 0 (-1 fails none). A failure raises "
        "MirJit's RuntimeError. Internal.");
    m.def(
        "_mir_jit_cache_info",
        []() {
            const bngsim::MirJitCache::Info info = bngsim::MirJitCache::info();
            py::dict out;
            out["hits"] = info.hits;
            out["compiles"] = info.compiles;
            out["modules"] = info.modules;
            out["unused"] = info.unused;
            out["unused_bytes"] = info.unused_bytes;
            out["budget_bytes"] = info.budget_bytes;
            return out;
        },
        "The process-wide cache of MIR builds (issue #2190): hits (lookups answered without a "
        "compile), compiles (MIR compiles this process has started, through the cache or not), "
        "modules (compiled modules kept), unused (those no simulator holds), unused_bytes (what "
        "those hold: MIR's heap, their code's address space and the source) and budget_bytes "
        "(BNGSIM_MIR_CACHE_MB in bytes, 0 when the cache is "
        "off). Internal.");
    m.def(
        "_mir_jit_cache_clear",
        []() {
            py::gil_scoped_release unlocked;
            return bngsim::MirJitCache::clear();
        },
        "Free the MIR builds in the process-wide cache that no simulator holds, and return how "
        "many (issue #2190). Internal.");
    // Issue #2319: a thread that reads the local time, for a test to fork
    // beside. On macOS, localtime_r holds the time zone's lock, which a child
    // forked while another thread held it never gets back.
    //
    // Internal — the leading underscore is the contract.
    m.def(
        "_read_local_time",
        [](double seconds) {
            py::gil_scoped_release unlocked;
            const auto end =
                std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
            long long reads = 0;
            while (std::chrono::steady_clock::now() < end) {
                const std::time_t now = std::time(nullptr);
                std::tm local{};
#ifdef _WIN32
                localtime_s(&local, &now);
#else
                localtime_r(&now, &local);
#endif
                ++reads;
            }
            return reads;
        },
        py::arg("seconds"),
        "Read the local time over and over for `seconds`, without Python's lock, and return how "
        "many times: a thread for a test to fork beside (issue #2319). Internal.");
    // Issue #2319: a thread that reads numbers in bngsim's "C" locale, for a
    // test to fork beside. macOS locks a locale object while strtod reads a
    // number in it, and a child forked while another thread held that lock has
    // it locked for good.
    //
    // Internal — the leading underscore is the contract.
    m.def(
        "_read_numbers",
        [](double seconds) {
            py::gil_scoped_release unlocked;
            const auto end =
                std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
            long long reads = 0;
            while (std::chrono::steady_clock::now() < end) {
                volatile double read = bngsim::c_strtod("0.1", nullptr);
                (void)read;
                ++reads;
            }
            return reads;
        },
        py::arg("seconds"),
        "Read a number in the \"C\" locale over and over for `seconds`, without Python's lock, and "
        "return how many times: a thread for a test to fork beside (issue #2319). Internal.");

    // ─── ModelBuilder (programmatic model construction) ──────────────────────
    py::class_<bngsim::ModelBuilder>(m, "ModelBuilder")
        .def(py::init<>())
        .def("add_parameter", &bngsim::ModelBuilder::add_parameter, py::arg("name"),
             py::arg("value"), py::arg("expression") = "", py::arg("is_expression") = false,
             py::arg("is_compartment_size") = false, py::arg("is_internal") = false,
             "Add a parameter. Returns 0-based index. is_expression=True means expression "
             "defines the value and `value` is only a seed; call order among such parameters "
             "need not be dependency order, since build() sorts them and every later "
             "re-derivation walks that order (issue #568). "
             "is_compartment_size=True marks the "
             "parameter as an SBML compartment size, whose value the loader folds into "
             "load-time constants a write cannot reach (per-species volume factors, "
             "amount-declared ICs, mass-action rate constants, SSA propensity volumes, the "
             "emitted inv_vf table), so set_param refuses a value-changing write instead of "
             "desyncing the two representations (issue #164). Default False leaves .net and "
             "every non-compartment parameter unchanged.")
        .def("add_species", &bngsim::ModelBuilder::add_species, py::arg("name"),
             py::arg("init_conc"), py::arg("fixed") = false, py::arg("volume_factor") = 1.0,
             py::arg("amount_valued") = false, py::arg("reported") = true,
             "Add a species. Returns 0-based index. volume_factor is the storage→amount "
             "conversion factor used by the SSA fire step (Δstorage = ±1/volume_factor "
             "per fire); SBML loaders pass the species's compartment volume V_c. Default "
             "1.0 leaves .net and V=1 SBML behavior unchanged. amount_valued=True makes "
             "the species participate in reaction species factors by its amount (stored × "
             "volume_factor) rather than the stored concentration (GH #75, "
             "hasOnlySubstanceUnits=true semantics); default False is byte-identical. "
             "reported=False keeps the species as full integrator state but omits it from "
             "the trajectory output columns (GH #71 — event-mutated parameters/compartments "
             "promoted to species); default True is byte-identical.")
        .def("add_species_param_ref", &bngsim::ModelBuilder::add_species_param_ref,
             py::arg("species_idx0"), py::arg("param_name"),
             "Record that species[species_idx0]'s initial concentration is "
             "controlled by the parameter named param_name. Used by CVODES "
             "forward sensitivity analysis to seed dY_i(0)/dp_k = 1 when "
             "p_k is requested via sensitivity_params.")
        .def(
            "add_observable",
            [](bngsim::ModelBuilder &self, const std::string &name,
               const std::vector<std::pair<int, double>> &entries) {
                return self.add_observable(name, entries);
            },
            py::arg("name"), py::arg("entries"),
            "Add an observable. entries = [(sp_idx_0based, factor), ...]. Returns 0-based index.")
        // Issue #597 — the three .net-specific steps `Model.from_net` took and
        // `bngsim._net_reader` could not, so a `.net` carrying a tfun(...)
        // loaded under one documented loader and died on an ExprTk "Undefined
        // symbol" under the other.
        .def("set_net_file_dir", &bngsim::ModelBuilder::set_net_file_dir, py::arg("dir"),
             "Set the directory a relative table-function path resolves against — the "
             "source .net file's own directory, which is where BNG writes the .tfun "
             "beside it. Empty leaves a relative path to resolve against the process's "
             "working directory.")
        .def("add_table_function_spec", &bngsim::ModelBuilder::add_table_function_spec,
             py::arg("func_name"), py::arg("filepath"), py::arg("index_name") = "time",
             py::arg("method") = "linear", py::arg("header_name") = "",
             "Register a file-backed table function to load during build(), before the "
             "function expressions that call it are compiled. func_name is the runtime "
             "identifier ExprTk calls as 'tfun_<func_name>()'; header_name is the .tfun "
             "column-2 header to accept and defaults to func_name. Take both, and the "
             "filepath, index_name and method, from net_function_tables() rather than "
             "reading tfun(...) syntax yourself.")
        .def("add_inline_table_function_spec",
             &bngsim::ModelBuilder::add_inline_table_function_spec, py::arg("func_name"),
             py::arg("xs"), py::arg("ys"), py::arg("index_name") = "time",
             py::arg("method") = "linear",
             "Register a table function whose data is inline in the model rather than in "
             "a file — BNG's tfun([xs],[ys],index) form. xs must be monotonically "
             "increasing and the same length as ys.")
        .def("add_function", &bngsim::ModelBuilder::add_function, py::arg("name"),
             py::arg("expression"), py::arg("deferred") = false,
             "Add a function (named expression). Returns 0-based index. A deferred "
             "function is read only by event assignments: the right-hand side and the "
             "event roots do not evaluate it (issue #1186).")
        .def(
            "add_reaction",
            [](bngsim::ModelBuilder &self, const std::vector<int> &reactants,
               const std::vector<int> &products, const std::string &type_str,
               const std::string &rate_law, double stat_factor, bool apply_species_factor,
               double ssa_volume_factor, bool per_species_volume_scaling, bool is_rate_rule_ode,
               int ssa_live_volume_idx0, double ssa_live_volume_exp, bool ode_only) {
                bngsim::RateLawType type;
                if (type_str == "elementary" || type_str == "Elementary")
                    type = bngsim::RateLawType::Elementary;
                else if (type_str == "functional" || type_str == "Functional")
                    type = bngsim::RateLawType::Functional;
                else if (type_str == "mm" || type_str == "MichaelisMenten")
                    type = bngsim::RateLawType::MichaelisMenten;
                else
                    throw py::value_error("Unknown rate law type: " + type_str +
                                          ". Use 'elementary', 'functional', or 'mm'.");
                return self.add_reaction(reactants, products, type, rate_law, stat_factor,
                                         apply_species_factor, ssa_volume_factor,
                                         per_species_volume_scaling, is_rate_rule_ode,
                                         ssa_live_volume_idx0, ssa_live_volume_exp, ode_only);
            },
            py::arg("reactants"), py::arg("products"), py::arg("type"), py::arg("rate_law"),
            py::arg("stat_factor") = 1.0, py::arg("apply_species_factor") = true,
            py::arg("ssa_volume_factor") = 1.0, py::arg("per_species_volume_scaling") = false,
            py::arg("is_rate_rule_ode") = false, py::arg("ssa_live_volume_idx0") = -1,
            py::arg("ssa_live_volume_exp") = 0.0, py::arg("ode_only") = false,
            "Add a reaction. type = 'elementary', 'functional', or 'mm'. "
            "apply_species_factor=False marks an SBML-style functional rate where the "
            "kinetic-law expression already includes the reactant population factor. "
            "ssa_volume_factor is an SSA-only multiplier converting an ODE-units rate "
            "(storage/time) to amount/time propensity; SBML loaders pass V_c (the "
            "reaction's compartment volume). Default 1.0 leaves .net and V=1 SBML "
            "behavior unchanged. per_species_volume_scaling=True is the cross-compartment "
            "ODE accumulator: compute_derivs divides the rate by each affected species's "
            "volume_factor instead of using a scalar rate. Default false preserves .net "
            "and uniform-V_s SBML behavior. is_rate_rule_ode=True (GH #81) marks a "
            "Functional `[] -> [X]` reaction compiled from an SBML rate rule; the SSA/PSA "
            "loop integrates X deterministically instead of firing it as a stochastic "
            "channel (ODE path unaffected). ssa_live_volume_idx0/ssa_live_volume_exp "
            "(GH #81) apply the SSA live-volume correction for a variable-volume "
            "compartment: the propensity is multiplied by (ssa_volume_factor/conc[idx])^exp "
            "where idx is the promoted compartment species and exp = n_h-1. Default "
            "idx0=-1 leaves .net / static-V byte-identical. Returns 0-based index.")
        .def("set_reaction_live_volume", &bngsim::ModelBuilder::set_reaction_live_volume,
             py::arg("rxn_idx0"), py::arg("ssa_live_volume_idx0"), py::arg("ssa_live_volume_exp"),
             "GH #81: set the SSA live-volume correction on an already-added reaction "
             "(rxn_idx0 = 0-based index from add_reaction). Used by the SBML loader to "
             "tag a variable-volume reaction once its event-resized compartment has been "
             "promoted to a species (which happens after reaction emission). No-op if "
             "rxn_idx0 is out of range.")
        .def("set_species_ode_live_volume", &bngsim::ModelBuilder::set_species_ode_live_volume,
             py::arg("species_idx0"), py::arg("live_idx0"),
             "GH #144 (case 4): set the cross-compartment ODE live-volume divide on a "
             "species. compute_derivs divides this species's per-species accumulation by "
             "conc[live_idx0] (the promoted compartment species = V_live) instead of its "
             "static volume_factor. No-op if species_idx0 is out of range.")
        .def("set_species_ssa_live_volume", &bngsim::ModelBuilder::set_species_ssa_live_volume,
             py::arg("species_idx0"), py::arg("live_idx0"),
             "Issue #741: under SSA/PSA, an event assignment of a concentration to this "
             "species is stored as value * conc[live_idx0] / volume_factor (V_live / "
             "V_static). No-op if species_idx0 is out of range.")
        .def("set_species_ssa_live_volume_param",
             &bngsim::ModelBuilder::set_species_ssa_live_volume_param, py::arg("species_idx0"),
             py::arg("param_idx0"),
             "Issues #1464/#1659: as set_species_ssa_live_volume, for a species in a "
             "compartment an assignment rule sizes, whose size is the value of parameter "
             "param_idx0. No-op if species_idx0 is out of range.")
        .def("set_species_rateof_amount", &bngsim::ModelBuilder::set_species_rateof_amount,
             py::arg("species_idx0"),
             "GH #231 (rateOf): mark a hasOnlySubstanceUnits=true species so its rateOf "
             "csymbol reports the amount-rate (volume_factor * stored-rate) instead of the "
             "stored d(conc)/dt. Correct for constant- and variable-volume compartments alike "
             "(the integrator stores amount/V_static). No-op if species_idx0 is out of range.")
        .def("set_species_continuous", &bngsim::ModelBuilder::set_species_continuous,
             py::arg("species_idx0"),
             "Issue #718: mark a state slot as a continuous quantity (a promoted SBML "
             "parameter or compartment, or an assignment- or rate-rule target) rather than a "
             "molecule count, so SSA/PSA do not round it to a whole number. No-op if "
             "species_idx0 is out of range.")
        .def("set_reaction_ssa_falling_factorial",
             &bngsim::ModelBuilder::set_reaction_ssa_falling_factorial, py::arg("rxn_idx0"),
             py::arg("terms"),
             "Give a Functional reaction an SSA falling factorial: terms is a list of "
             "(0-based species index, m) for each species its kinetic law holds to the "
             "power m >= 2, so the SSA propensity takes n(n-1)...(n-m+1) where the law has "
             "n^m. The ODE path ignores it. No-op if rxn_idx0 is out of range.")
        .def("add_reaction_live_volume_term", &bngsim::ModelBuilder::add_reaction_live_volume_term,
             py::arg("rxn_idx0"), py::arg("live_idx0"), py::arg("v_static"), py::arg("exp"),
             "GH #144 (case 4): append a cross-compartment SSA live-volume term to a "
             "reaction. compute_rxn_rate multiplies the SSA propensity by "
             "(v_static / conc[live_idx0])^exp. One term per variable-volume compartment "
             "the reaction touches. No-op if rxn_idx0 is out of range.")
        .def("set_species_volume_param", &bngsim::ModelBuilder::set_species_volume_param,
             py::arg("species_idx0"), py::arg("param_idx0"),
             py::arg("initial_amount") = std::numeric_limits<double>::quiet_NaN(),
             "Issue #170: bind a species' storage convention to the compartment-size "
             "PARAMETER it came from, so set_param re-derives volume_factor (and, when "
             "initial_amount is given, the stored IC = amount/V) instead of leaving them at "
             "their load-time values. No-op if species_idx0 is out of range.")
        .def("set_reaction_ssa_volume_param", &bngsim::ModelBuilder::set_reaction_ssa_volume_param,
             py::arg("rxn_idx0"), py::arg("param_idx0"),
             "Issue #170: bind a reaction's SSA propensity volume to a compartment-size "
             "parameter, so compute_rxn_rate reads the live value rather than the number "
             "baked at load. No-op if rxn_idx0 is out of range.")
        .def("set_param_volume_write_refused",
             &bngsim::ModelBuilder::set_param_volume_write_refused, py::arg("name"),
             "Issue #170: mark a compartment size this loader could not resolve to a live "
             "volume, so set_param keeps refusing a value-changing write to it. No-op if "
             "the name is not a known parameter.")
        .def(
            "add_event",
            [](bngsim::ModelBuilder &self, const std::string &id, const std::string &trigger_expr,
               const std::vector<std::pair<int, std::string>> &assignments, double delay,
               int priority, bool persistent, bool initial_value, bool use_values_from_trigger_time,
               const std::string &delay_expr, const std::string &priority_expr,
               const std::vector<bool> &assignment_ode_only) {
                self.add_event(id, trigger_expr, assignments, delay, priority, persistent,
                               initial_value, use_values_from_trigger_time, delay_expr,
                               priority_expr, assignment_ode_only);
            },
            py::arg("id"), py::arg("trigger_expr"), py::arg("assignments"), py::arg("delay") = 0.0,
            py::arg("priority") = 0, py::arg("persistent") = true, py::arg("initial_value") = true,
            py::arg("use_values_from_trigger_time") = true, py::arg("delay_expr") = "",
            py::arg("priority_expr") = "", py::arg("assignment_ode_only") = std::vector<bool>{},
            "Add a discrete event. assignments = [(sp_idx_0based, value_expr_str), ...]. "
            "delay_expr/priority_expr (when non-empty) override the constant "
            "delay/priority: the delay is evaluated when the event is triggered, the "
            "priority when it executes (issue #752). assignment_ode_only (GH #81) is a "
            "parallel bool list; true entries apply under ODE only and are skipped under "
            "SSA (the compartment-resize concentration rescale that must not perturb counts).")
        .def("set_last_event_assignment_rescale",
             &bngsim::ModelBuilder::set_last_event_assignment_rescale, py::arg("assign_idx0"),
             py::arg("size_expr"), py::arg("base_assign_idx0"),
             "Issue #936: mark an assignment of the most recently added event as the "
             "concentration rescale a compartment resize injects. size_expr is the "
             "compartment's size; base_assign_idx0 the event's own assignment to the same "
             "species, or -1. The engine stores base * size before / size after the event's "
             "other assignments rather than the assignment's expression.")
        .def("set_last_event_size_jump", &bngsim::ModelBuilder::set_last_event_size_jump,
             py::arg("compartment"), py::arg("before") = "",
             "Issue #1054: mark the most recently added event as the rescale where the "
             "piecewise assignment-rule size of the compartment jumps. The ODE engine "
             "executes it before the other events of its instant read their trigger, "
             "values and delay. before, where given, is the compartment's size before "
             "the jump (issue #1181).")
        .def("set_compute_conservation_laws", &bngsim::ModelBuilder::set_compute_conservation_laws,
             py::arg("enabled"),
             "Enable/disable conservation-law detection in build() (GH #102). The "
             "detector is dense O(n_species^3) Gaussian elimination consumed only by the "
             "steady-state solver; disable it to keep setup O(reactions) for very large "
             "ODE-only networks (~100K species). Default True preserves existing behavior.")
        .def("add_discontinuity_trigger", &bngsim::ModelBuilder::add_discontinuity_trigger,
             py::arg("condition_expr"),
             "Register a time-dependent inequality condition (e.g. 'time()<=0.125') as a "
             "discontinuity trigger (GH #72). It is compiled and registered as a CVODE root so "
             "the ODE integrator stops at the time threshold and cannot step over a narrow "
             "forcing pulse encoded by a piecewise assignment rule. No state assignment; "
             "duplicate strings are ignored.")
        .def("enable_rateof", &bngsim::ModelBuilder::enable_rateof,
             "Enable SBML rateOf csymbol support (GH #106). Call when the model references "
             "rateOf(species) in event triggers or rate-rule / assignment-rule functions "
             "(emitted as 'rate_of__<species>' tokens). build() then sizes the live "
             "derivative buffer and registers the accessor variables those expressions read.")
        .def("build", &bngsim::ModelBuilder::build,
             "Finalize and build the NetworkModel. Builder is consumed.");

    // ─── Module-level functions ──────────────────────────────────────────────

    // Issue #597 — the .net loader's own reading of one functions line's
    // tfun(...) calls, exposed so `bngsim._net_reader` registers the same
    // tables from the same spec parse instead of growing a second reading of
    // tfun(...) syntax in Python to disagree with this one.
    m.def(
        "net_function_tables",
        [](const std::string &func_name, const std::string &expression) {
            auto result = bngsim::net_function_tables(func_name, expression);
            py::list tables;
            for (const auto &table : result.tables) {
                py::dict d;
                d["name"] = table.name;
                d["header_name"] = table.header_name;
                d["filepath"] = table.filepath;
                d["xs"] = table.xs;
                d["ys"] = table.ys;
                d["index_name"] = table.index_name;
                d["method"] = table.method;
                d["is_inline"] = table.is_inline;
                tables.append(std::move(d));
            }
            py::dict out;
            out["expression"] = result.expression;
            out["tables"] = std::move(tables);
            return out;
        },
        py::arg("func_name"), py::arg("expression"),
        "Read the tfun(...) calls out of one .net functions line. Returns "
        "{'expression': the expression to hand ModelBuilder.add_function, 'tables': "
        "[{name, header_name, filepath, xs, ys, index_name, method, is_inline}, ...]} — "
        "each entry an argument pack for add_table_function_spec (is_inline False) or "
        "add_inline_table_function_spec (True). A line naming no table comes back with "
        "its expression unchanged and no tables.");

    // Issue #803 — the loader's reading of a whole .net file, before the build,
    // so `bngsim.parse_net_file` returns this reading instead of parsing the
    // text a second time in Python. Indices come back 0-based, as ModelBuilder
    // takes them.
    m.def(
        "net_file_structure",
        [](const std::string &path) {
            // The loader's whole load, parse and build: the values reported are
            // the ones the built model holds, and a file the build refuses is
            // refused here. The dict is built here in its final shape, so
            // parse_net_file does not walk every reaction a second time in Python.
            bngsim::NetFileStructure parsed;
            std::vector<double> values;
            std::vector<double> initial;
            std::vector<bngsim::RateLawType> types;
            try {
                parsed = bngsim::parse_net_file_structure(path);
                auto model = bngsim::build_net_file_structure(parsed);
                values.reserve(parsed.params.size());
                for (const auto &p : parsed.params)
                    values.push_back(model.get_param(p.name));
                for (const auto &sp : model.species())
                    initial.push_back(sp.initial_conc);
                // The type build() resolved, not the parse's: an elementary rate
                // column that names a function is functional. One rule, the
                // builder's, rather than a second reading of it in Python.
                for (const auto &rxn : model.reactions())
                    types.push_back(rxn.rate_law_type);
                if (initial.size() != parsed.species.size() ||
                    types.size() != parsed.reactions.size()) {
                    throw std::runtime_error(
                        "the built model's species or reactions do not line up with the "
                        "records they were built from");
                }
            } catch (const std::exception &e) {
                // The prefix the core's from_net uses. Model.from_net re-raises
                // that as bngsim.ModelError; this one stays ValueError, as
                // parse_net_file documents.
                throw py::value_error(std::string("Failed to load .net file: ") + e.what());
            }
            py::list params;
            for (size_t i = 0; i < parsed.params.size(); ++i) {
                const auto &p = parsed.params[i];
                params.append(py::make_tuple(p.name, values[i], p.expression, p.is_expression));
            }
            py::list species;
            py::list species_ic_params;
            for (size_t i = 0; i < parsed.species.size(); ++i) {
                const auto &s = parsed.species[i];
                species.append(py::make_tuple(s.name, initial[i], s.fixed));
                if (s.is_param_ref)
                    species_ic_params.append(py::make_tuple(static_cast<int>(i), s.param_ref_name));
            }
            py::list functions;
            for (const auto &f : parsed.functions)
                functions.append(py::make_tuple(f.name, f.expression));
            py::list observables;
            for (const auto &o : parsed.observables) {
                py::list entries;
                for (const auto &[sp_idx_1, factor] : o.entries)
                    entries.append(py::make_tuple(sp_idx_1 - 1, factor));
                observables.append(py::make_tuple(o.name, std::move(entries)));
            }
            py::list reactions;
            for (size_t ri = 0; ri < parsed.reactions.size(); ++ri) {
                const auto &r = parsed.reactions[ri];
                py::list reactants;
                for (int i : r.reactant_indices_1based)
                    reactants.append(i - 1);
                py::list products;
                for (int i : r.product_indices_1based)
                    products.append(i - 1);
                py::dict d;
                d["reactants"] = std::move(reactants);
                d["products"] = std::move(products);
                py::list legacy_constants;
                switch (types[ri]) {
                case bngsim::RateLawType::Elementary:
                    d["type"] = "elementary";
                    d["rate_law"] = r.rate_law_name;
                    break;
                case bngsim::RateLawType::Functional:
                    d["type"] = "functional";
                    d["rate_law"] = r.rate_law_name;
                    break;
                case bngsim::RateLawType::MichaelisMenten:
                    d["type"] = "mm";
                    d["rate_law"] = r.mm_kcat_name + "," + r.mm_km_name;
                    legacy_constants.append(r.mm_kcat_name);
                    legacy_constants.append(r.mm_km_name);
                    break;
                }
                d["legacy_constants"] = std::move(legacy_constants);
                d["stat_factor"] = r.stat_factor;
                reactions.append(std::move(d));
            }
            py::dict out;
            out["parameters"] = std::move(params);
            out["species"] = std::move(species);
            out["species_ic_params"] = std::move(species_ic_params);
            out["observables"] = std::move(observables);
            out["functions"] = std::move(functions);
            out["reactions"] = std::move(reactions);
            out["net_file_dir"] = parsed.net_file_dir;
            out["load_warnings"] = parsed.load_warnings;
            return out;
        },
        py::arg("path"),
        "Read a .net file the way Model.from_net does, and return the reading as "
        "parse_net_file's dict: {'parameters': [(name, value, expression, is_expression), "
        "...], 'species': [(name, init_conc, is_fixed), ...], 'species_ic_params': "
        "[(species_idx0, param_name), ...], 'observables': [(name, [(species_idx0, factor), "
        "...]), ...], 'functions': [(name, expression), ...], 'reactions': [{reactants, "
        "products, type, rate_law, legacy_constants, stat_factor}, ...], 'net_file_dir', "
        "'load_warnings'}. The records are the ones the loader hands ModelBuilder; each "
        "parameter's value, each species' concentration and each reaction's type are taken "
        "from the model it builds from them. The build runs here too, so a file "
        "Model.from_net refuses is refused, with ValueError. An expression-valued initial "
        "concentration is a lifted _InitialConc<N> parameter; Sat/Hill rate laws come back "
        "rewritten as functional ones.");

    // Issue #844 — the loader's refusal of a parameter that reads the state, for
    // build_model_from_parsed, which makes phase 2's calls from a dict that may
    // have been edited. One implementation for both doors.
    m.def(
        "net_refuse_parameters_that_read_state",
        [](const std::vector<std::tuple<std::string, double, std::string, bool>> &params,
           const std::vector<std::pair<std::string, std::string>> &functions,
           const std::vector<std::string> &observable_names) {
            std::vector<bngsim::ParsedParam> ps;
            ps.reserve(params.size());
            for (const auto &[name, value, expression, is_expression] : params)
                ps.push_back({name, value, expression, is_expression});
            std::vector<bngsim::ParsedFunction> fs;
            fs.reserve(functions.size());
            for (const auto &[name, expression] : functions)
                fs.push_back({name, expression});
            std::vector<bngsim::ParsedObservable> os;
            os.reserve(observable_names.size());
            for (const auto &name : observable_names)
                os.push_back({name, {}});
            bngsim::refuse_parameters_that_read_state(ps, fs, os);
        },
        py::arg("parameters"), py::arg("functions"), py::arg("observable_names"),
        "Raise if a parameter expression reads an observable or a function, as the .net "
        "loader refuses one (issue #844): a parameter is evaluated once at build, before "
        "either has a value, so it would silently be 0. A name that is also a parameter "
        "is not state.");

    // ─── The printer ExprTk reads through (issue #1921) ─────────────────────
    //
    // Every text ExprTkEvaluator::compile() is given goes to
    // bngsim._expr_engine.engine_text with the evaluator's names, and what
    // that returns is what ExprTk compiles.
    py::class_<ExpressionNamesHandle>(
        m, "_ExpressionNames",
        "The names an evaluator holds, as the printer sees them while it prints one text: "
        "`name in names` is whether the model has a scalar so named; names.key(name) is the "
        "symbol-table key the name is registered under; names.is_function(name) whether a "
        "function is registered so named. Valid only during the call.")
        .def(
            "__contains__",
            [](const ExpressionNamesHandle &h, const std::string &name) {
                return h.get().is_scalar(name);
            },
            py::arg("name"))
        .def(
            "key",
            [](const ExpressionNamesHandle &h, const std::string &name) {
                return h.get().key(name);
            },
            py::arg("name"))
        .def(
            "is_function",
            [](const ExpressionNamesHandle &h, const std::string &name) {
                return h.get().is_function(name);
            },
            py::arg("name"));
    m.def(
        "_exprtk_literal",
        [](const std::string &literal) { return bngsim::expr_compat::exact_literals(literal); },
        py::arg("literal"),
        "A spelling of the number literal `literal` that ExprTk reads as the double strtod "
        "gives: the literal itself where ExprTk reads it so, otherwise an exact form.");
    main_thread_ident =
        py::module_::import("threading").attr("main_thread")().attr("ident").cast<unsigned long>();
    bngsim::set_expression_printer(tree_printer);
    m.def(
        "_print_through_tree",
        [](bool on) {
            const bool was = bngsim::has_expression_printer();
            bngsim::set_expression_printer(on ? bngsim::ExpressionPrinter(tree_printer)
                                              : bngsim::ExpressionPrinter());
            return was;
        },
        py::arg("on"),
        "For the oracle and tests that compare the two readings: with False, "
        "ExprTkEvaluator::compile() reads text with the engine's own reading, as a program "
        "without Python does, in place of the tree's print; with True, through the tree "
        "again. Returns whether it was printing through the tree. Not synchronized with "
        "compiles on other threads.");

    m.def(
        "reserved_names",
        []() {
            auto names = bngsim::reserved_names();
            py::dict d;
            d["constants"] = names.constants;
            d["functions"] = names.functions;
            return d;
        },
        "Return dict of reserved constant and function names");

    py::class_<CNumericLocaleBlock>(m, "_CNumericLocale",
                                    "Context manager: numbers read and written in the \"C\" "
                                    "locale on this thread for the length of the block (#1235)")
        .def(py::init<>())
        .def("__enter__", [](CNumericLocaleBlock &b) { b.scope.emplace(); })
        .def("__exit__", [](CNumericLocaleBlock &b, const py::args &) { b.scope.reset(); });

    // --- find_steady_state ---
    m.def(
        "find_steady_state",
        [](bngsim::NetworkModel &model, const bngsim::SteadyStateOptions &opts) {
            bngsim::SteadyStateResult result;
            {
                py::gil_scoped_release release;
                result = bngsim::find_steady_state(model, opts);
            }
            return result;
        },
        py::arg("model"), py::arg("opts") = bngsim::SteadyStateOptions{},
        "Find steady state of the ODE system (releases GIL)");

    // Version info — set via the BNGSIM_VERSION_STR compile define so
    // pyproject.toml stays the single source of truth (issue #31).
#ifndef BNGSIM_VERSION_STR
#error "BNGSIM_VERSION_STR not defined — CMake should set it from pyproject.toml"
#endif
    m.attr("__version__") = BNGSIM_VERSION_STR;

    // GH #84: whether this build links the optimized BLAS dense factor backend
    // (Accelerate / system LAPACK). When false, the dense path always uses the
    // built-in dense LU and the density-aware gate is a no-op.
#ifdef BNGSIM_HAS_LAPACK_DENSE
    m.attr("HAS_LAPACK_DENSE") = true;
#else
    m.attr("HAS_LAPACK_DENSE") = false;
#endif

    // Issue #1929: whether a run counts the steps CVODE takes where t + h == t.
#ifdef BNGSIM_SUNDIALS_COUNTS_ROUNDOFF_STEPS
    m.attr("COUNTS_ROUNDOFF_STEPS") = true;
#else
    m.attr("COUNTS_ROUNDOFF_STEPS") = false;
#endif

    // Build-provenance stamp (issue #125): the source commit this binary was
    // compiled from, set via the BNGSIM_BUILD_COMMIT_STR compile define. Unlike
    // __version__ (which only moves on a pyproject bump), this moves with every
    // C++ edit, so the Python-side guard (bngsim/_build_provenance.py) and the
    // investigation oracles can print exactly which source produced the loaded
    // binary. Defaults to "unknown" if CMake could not resolve git.
#ifndef BNGSIM_BUILD_COMMIT_STR
#define BNGSIM_BUILD_COMMIT_STR "unknown"
#endif
    m.attr("__build_commit__") = BNGSIM_BUILD_COMMIT_STR;

    // Which pybind11 built this binary (issue #288). Nothing recorded that
    // before — not the wheel, not the extension — so a build that resolved
    // pybind11 from some unrelated interpreter's site-packages instead of the
    // one its own [build-system] requires had installed produced an artifact
    // indistinguishable from the intended one. CMake stamps the version
    // find_package actually loaded; "unknown" only if that define is missing.
#ifndef BNGSIM_PYBIND11_VERSION_STR
#define BNGSIM_PYBIND11_VERSION_STR "unknown"
#endif
    m.attr("__pybind11_version__") = BNGSIM_PYBIND11_VERSION_STR;

    // ── GH #190: structure-specialized SSA propensity-vector codegen ────────────
    // Emit the model's structure-specialized propensity source (rate constants
    // read from a runtime params[] arg, only the structural factor baked).
    // Issue #2349 (part 2): what the compiled Functional SSA propensities are
    // written from, as plain lists and dicts for bngsim._codegen.
    m.def(
        "ssa_propensity_plan",
        [](const bngsim::NetworkModel &model) {
            const auto plan = model.ssa_propensity_plan();
            py::list rxns;
            for (const auto &r : plan.reactions) {
                py::dict d;
                d["rate_param_idx0"] = r.rate_param_idx0;
                py::list mult;
                for (const auto &[si, count] : r.multiplicities)
                    mult.append(py::make_tuple(si, count));
                d["multiplicities"] = mult;
                d["reads_functions"] = r.reads.reads_functions;
                d["decided"] = r.reads.decided;
                d["observables"] = r.reads.plan.observables;
                d["groups"] = r.reads.plan.groups;
                d["full"] = r.reads.plan.full;
                rxns.append(d);
            }
            py::list groups;
            for (const auto &g : plan.groups) {
                py::dict d;
                d["functions"] = g.functions;
                d["params"] = g.params;
                // Whether, not which: a group over a network's species listed
                // them all, for every construction (issue #2349).
                d["reads_species"] = !g.reads.species.empty();
                d["clock"] = g.reads.clock;
                groups.append(d);
            }
            py::dict out;
            out["reactions"] = rxns;
            out["groups"] = groups;
            out["function_param"] = plan.function_param;
            return out;
        },
        py::arg("model"),
        "Per reaction its rate parameter, reactant multiplicities (in the order the "
        "SSA multiplies them) and read plan; per function group, in evaluation order, "
        "its functions, the parameters they write, and whether it reads a species and "
        "the clock; per function, the parameter it writes (issue #2349).");
    m.def(
        "emit_ssa_propensity_source_structure",
        [](bngsim::NetworkModel &model) { return model.emit_ssa_propensity_source_structure(); },
        py::arg("model"),
        "Emit STRUCTURE-specialized C for the full SSA propensity vector — rate "
        "constants read from a runtime params[] argument, signature "
        "bngsim_ssa_propensities(const double* x, const double* p, double* a); "
        "the source/.so cache key depends only on model structure. Returns "
        "(source, n_unsupported).");

    // Benchmark the structure-specialized propensity kernel (cc + MIR) against the
    // per-reaction compute_propensity() loop. All timing is native (C++ loops), so
    // it isolates the kernel from Python overhead. n_iters full-vector fills each.
    m.def(
        "bench_ssa_propensity_jit",
        [](bngsim::NetworkModel &model, int n_iters) {
            namespace chr = std::chrono;
            const int ns = model.n_species();
            const int nr = model.n_reactions();
            const int last = nr > 0 ? nr - 1 : 0;
            std::vector<double> x(static_cast<size_t>(ns), 0.0);
            model.get_state_into(x.data());
            std::vector<double> pvals;
            for (const auto &pp : model.parameters())
                pvals.push_back(pp.value);
            std::vector<double> a_ref(static_cast<size_t>(nr), 0.0);
            std::vector<double> a_k(static_cast<size_t>(nr), 0.0);

            // Reference: the current per-reaction native propensity loop.
            volatile double sink = 0.0;
            auto t0 = chr::steady_clock::now();
            for (int it = 0; it < n_iters; ++it) {
                for (int r = 0; r < nr; ++r)
                    a_ref[r] = model.compute_propensity(r, x.data());
                sink += a_ref[last];
            }
            auto t1 = chr::steady_clock::now();
            const double per_rxn_ns =
                chr::duration<double, std::nano>(t1 - t0).count() / std::max(1, n_iters);

            auto emitted = model.emit_ssa_propensity_source_structure();
            const std::string &src = emitted.first;
            const int n_unsupported = emitted.second;
            using PropFn = void (*)(const double *, const double *, double *);

            auto bench_backend = [&](auto make_fn) -> std::pair<double, double> {
                try {
                    PropFn fn = make_fn();
                    auto j0 = chr::steady_clock::now();
                    for (int it = 0; it < n_iters; ++it) {
                        fn(x.data(), pvals.data(), a_k.data());
                        sink += a_k[last];
                    }
                    auto j1 = chr::steady_clock::now();
                    double ns_per =
                        chr::duration<double, std::nano>(j1 - j0).count() / std::max(1, n_iters);
                    double mrel = 0.0;
                    for (int r = 0; r < nr; ++r) {
                        const double d = std::fabs(a_k[r] - a_ref[r]);
                        const double mg = std::max(std::fabs(a_k[r]), std::fabs(a_ref[r]));
                        if (mg > 1e-300)
                            mrel = std::max(mrel, d / mg);
                    }
                    return {ns_per, mrel};
                } catch (const std::exception &) {
                    return {-1.0, -1.0};
                }
            };

            // MIR in-process kernel (if built); cc -O3 kernel (the shipped path).
            std::unique_ptr<bngsim::MirJit> mir;
            auto [mir_ns, mir_max_rel] = bench_backend([&]() {
                mir = std::make_unique<bngsim::MirJit>(src);
                return mir->symbol<PropFn>("bngsim_ssa_propensities");
            });
            std::unique_ptr<bngsim::CcJit> cc;
            double cc_compile_ms = -1.0;
            auto [cc_ns, cc_max_rel] = bench_backend([&]() {
                std::remove(bngsim::CcJit::cache_path(src).c_str());
                auto k0 = chr::steady_clock::now();
                cc = std::make_unique<bngsim::CcJit>(src);
                auto k1 = chr::steady_clock::now();
                cc_compile_ms = chr::duration<double, std::milli>(k1 - k0).count();
                return cc->symbol<PropFn>("bngsim_ssa_propensities");
            });
            (void)sink;

            py::dict out;
            out["n_species"] = ns;
            out["n_reactions"] = nr;
            out["n_unsupported"] = n_unsupported;
            out["per_rxn_ns"] = per_rxn_ns;
            out["mir_ns"] = mir_ns;
            out["mir_max_rel"] = mir_max_rel;
            out["cc_ns"] = cc_ns;
            out["cc_compile_ms"] = cc_compile_ms;
            out["cc_max_rel"] = cc_max_rel;
            out["cc_speedup"] = cc_ns > 0.0 ? per_rxn_ns / cc_ns : 0.0;
            out["source_bytes"] = static_cast<int>(src.size());
            return out;
        },
        py::arg("model"), py::arg("n_iters") = 200000,
        "GH #190: benchmark the structure-specialized SSA propensity kernel "
        "(cc -O3 and MIR) vs the per-reaction compute_propensity loop.");
}
