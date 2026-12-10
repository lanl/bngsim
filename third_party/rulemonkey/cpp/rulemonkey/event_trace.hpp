#pragma once

// Event trace (issue #177).  A dev-only record of which complexes and
// molecules each accepted event read and wrote, for measuring how many events
// of a trajectory could run concurrently (harness/event_trace_width.py).
//
// Compiled in only with -DRULEMONKEY_ENABLE_DEV_PROFILES=ON (`kEventTrace` in
// engine_profile.hpp), and active only when RM_EVENT_TRACE names a file:
//
//   RM_EVENT_TRACE=<path>          write the trace here
//   RM_EVENT_TRACE_START=<n>       first accepted event to record (default 0)
//   RM_EVENT_TRACE_START_TIME=<t>  ...and not before model time t (default 0)
//   RM_EVENT_TRACE_MAX=<n>         events to record (default 1000000)
//   RM_EVENT_TRACE_SAMPLE=<k>      rule totals every k events (default 100)
//   RM_EVENT_TRACE_HEAVY=<j>       per-molecule maxima every j samples
//                                  (default 100)
//   RM_EVENT_TRACE_EXIT=1          exit the process once the trace is full,
//                                  without writing the run's output
//
// Tracing only reads engine state, so a run's output is unchanged unless
// RM_EVENT_TRACE_EXIT cuts it short.  One engine per process traces: under
// `rm_driver --reps` the first engine to run claims the file and the others
// say so on stderr and run untraced.  The trace covers the first run() call
// that reaches the start event; it is closed when that call returns.
//
// File layout: native byte order (little-endian on every platform RuleMonkey
// builds on), no padding; harness/event_trace_width.py is the reader and its
// docstring repeats the layout.
//
//   header  "RMTRACE1" u32 version=1
//           i64 start_event  f64 start_time  i64 max_events
//           i32 sample_every i32 heavy_every i32 n_fixed_species
//           i32 n_types   { str name }
//           i32 n_rules   { str name, i32 molecularity, i32 seed_type_a,
//                           i32 seed_type_b, u32 flags, f64 rate_value,
//                           f64 symmetry_factor, f64 corr_a, f64 corr_b }
//           str = u32 length + bytes
//           rule flags: 1 local rate, 2 reads a global observable,
//             4 three or more reactant patterns, 8 dynamic rate,
//             16 slot A counted per complex, 32 slot B counted per complex,
//             64 rate law not elementary, 128 needs whole-complex expansion,
//             256 total rate
//   records, each a u8 tag:
//     'B'  i64 event  f64 time  i32 live_mols  i32 live_complexes
//     'S'  i64 event  f64 time  i32 live_mols  i32 live_complexes
//          n_rules x { f64 propensity, f64 a_total, f64 b_total }
//          n_types x { i32 live molecules }
//     'H'  i64 event  i32 largest_complex  n_rules x { i32 max count_a,
//          i32 max count_b }
//     'E'  i64 event  f64 time  i32 rule  u8 flags
//          u16 n { i32 complex, i32 size }   reactant complexes, before firing
//          u16 n { i32 complex }             complexes of the live affected
//                                            molecules, after firing
//          u32 n { i32 molecule }            FireResult::affected
//          event flags: 1 bond changed, 2 created a molecule,
//            4 deleted a molecule, 8 rule reads a global observable,
//            16 rule has a local rate
//     'Z'  i64 next_event  f64 time  i32 live_mols  i32 live_complexes
//          i64 null_events_while_tracing

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace rulemonkey::detail {

class EventTrace {
public:
  EventTrace() = default;
  EventTrace(const EventTrace&) = delete;
  EventTrace& operator=(const EventTrace&) = delete;
  EventTrace(EventTrace&&) = delete;
  EventTrace& operator=(EventTrace&&) = delete;
  ~EventTrace() { close(); }

  // Read the environment once.  True only on the call that opens the file
  // (the engine's first run() with RM_EVENT_TRACE set); the caller then
  // writes the header.  Later calls return false, so a second run() whose
  // first did not reach the start event does not write a second header.
  bool configure() {
    if (configured_)
      return false;
    configured_ = true;
    const char* path = std::getenv("RM_EVENT_TRACE"); // NOLINT(concurrency-mt-unsafe)
    if (path == nullptr || path[0] == '\0')
      return false;
    if (claimed().exchange(true)) {
      std::fprintf(stderr,
                   "[event_trace] another engine in this process holds %s; "
                   "this one runs untraced\n",
                   path);
      return false;
    }
    start_event_ = env_i64("RM_EVENT_TRACE_START", 0);
    start_time_ = env_f64("RM_EVENT_TRACE_START_TIME", 0.0);
    max_events_ = env_i64("RM_EVENT_TRACE_MAX", 1000000);
    sample_every_ = static_cast<int>(env_i64("RM_EVENT_TRACE_SAMPLE", 100));
    heavy_every_ = static_cast<int>(env_i64("RM_EVENT_TRACE_HEAVY", 100));
    exit_when_full_ = env_i64("RM_EVENT_TRACE_EXIT", 0) != 0;
    if (max_events_ <= 0 || sample_every_ <= 0 || heavy_every_ <= 0) {
      std::fprintf(stderr, "[event_trace] RM_EVENT_TRACE_MAX, _SAMPLE and _HEAVY "
                           "must be positive; tracing off\n");
      return false;
    }
    fp_ = std::fopen(path, "wb"); // NOLINT(cppcoreguidelines-owning-memory)
    if (fp_ == nullptr) {
      std::fprintf(stderr, "[event_trace] cannot open %s; tracing off\n", path);
      return false;
    }
    path_ = path;
    return true;
  }

  bool open() const { return fp_ != nullptr; }
  bool started() const { return started_; }
  bool full() const { return written_ >= max_events_; }
  bool exit_when_full() const { return exit_when_full_; }
  int64_t start_event() const { return start_event_; }
  double start_time() const { return start_time_; }
  int64_t max_events() const { return max_events_; }
  int sample_every() const { return sample_every_; }
  int heavy_every() const { return heavy_every_; }
  const std::string& path() const { return path_; }

  // Whether accepted event `event` at model time `t` is to be recorded.
  // Sets started() on the first one.
  bool wants(int64_t event, double t) {
    if (fp_ == nullptr || full())
      return false;
    if (!started_) {
      if (event < start_event_ || t < start_time_)
        return false;
      started_ = true;
    }
    return true;
  }

  // Whether the event about to be recorded is due a rule-total sample, and a
  // per-molecule-maxima sample.  Both fire on the first recorded event.
  bool sample_due() const { return written_ % sample_every_ == 0; }
  bool heavy_due() const {
    return written_ % (static_cast<int64_t>(sample_every_) * heavy_every_) == 0;
  }
  void count_event() { ++written_; }
  int64_t written() const { return written_; }

  // Raw writers.
  void u8(uint8_t v) { put(&v, sizeof v); }
  void u16(uint16_t v) { put(&v, sizeof v); }
  void u32(uint32_t v) { put(&v, sizeof v); }
  void i32(int32_t v) { put(&v, sizeof v); }
  void i64(int64_t v) { put(&v, sizeof v); }
  void f64(double v) { put(&v, sizeof v); }
  void str(const std::string& s) {
    u32(static_cast<uint32_t>(s.size()));
    put(s.data(), s.size());
  }
  void i32s(const std::vector<int>& v) {
    if (!v.empty())
      put(v.data(), v.size() * sizeof(int));
  }

  void close() {
    if (fp_ != nullptr) {
      std::fclose(fp_); // NOLINT(cppcoreguidelines-owning-memory)
      fp_ = nullptr;
    }
  }

  // Scratch the engine reuses between events.
  std::vector<int> scratch_cx;
  std::vector<int> scratch_size;
  std::vector<int> scratch_post;
  std::vector<int> scratch_aff;

private:
  static std::atomic<bool>& claimed() {
    static std::atomic<bool> c{false};
    return c;
  }
  static int64_t env_i64(const char* name, int64_t dflt) {
    const char* v = std::getenv(name); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || v[0] == '\0')
      return dflt;
    return std::strtoll(v, nullptr, 10);
  }
  static double env_f64(const char* name, double dflt) {
    const char* v = std::getenv(name); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || v[0] == '\0')
      return dflt;
    return std::strtod(v, nullptr);
  }
  void put(const void* p, size_t n) {
    if (fp_ != nullptr && std::fwrite(p, 1, n, fp_) != n) {
      std::fprintf(stderr, "[event_trace] write to %s failed; tracing off\n", path_.c_str());
      close();
    }
  }

  std::FILE* fp_ = nullptr;
  std::string path_;
  bool configured_ = false;
  bool started_ = false;
  bool exit_when_full_ = false;
  int64_t start_event_ = 0;
  double start_time_ = 0.0;
  int64_t max_events_ = 0;
  int sample_every_ = 100;
  int heavy_every_ = 100;
  int64_t written_ = 0;
};

} // namespace rulemonkey::detail
