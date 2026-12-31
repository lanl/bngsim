// The forward-sensitivity columns of a held run (held_columns.hpp).

#include "held_columns.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace bngsim {

namespace {

// How fast flip `fl` moves in column `c`: 0 where the plan gives nothing, or where the
// right-hand side does not read its slot.
double moves_of(const HeldFlip &fl, int c) {
    return fl.in_rhs && !fl.moves.empty() ? fl.moves[static_cast<std::size_t>(c)] : 0.0;
}

// Whether one of a parameter's case shifts is the rate `m` a crossing
// moves at, as run() matches them (comoving_enter).
bool same_rate(double shift, double m) {
    return std::fabs(shift - m) <= 1e-9 * std::max(1.0, std::fabs(shift));
}

} // namespace

// ─── HeldFrames ─────────────────────────────────────────────────────────────

// The places the loop restarts at: an instant with a flip the system
// reads, and a smooth pulse's stop; one entry where both are on one
// double, as the loop takes them.
CvodeSimulator::Impl::HeldFrames::HeldFrames(Impl &impl, SensitivityState &sens,
                                             const HeldPlan &plan, double t0)
    : impl_(impl), sens_(sens), n_(impl.model.n_species()) {
    for (const HeldInstant &in : plan.instants)
        if (std::any_of(in.flips.begin(), in.flips.end(),
                        [](const HeldFlip &fl) { return fl.in_rhs; }))
            crossings_.push_back({in.t, &in});
    for (double t : plan.stops)
        if (t > t0)
            crossings_.push_back({t, nullptr});
    std::stable_sort(
        crossings_.begin(), crossings_.end(), [](const Crossing &a, const Crossing &b) {
            return a.t < b.t || (a.t == b.t && a.instant != nullptr && b.instant == nullptr);
        });
    crossings_.erase(std::unique(crossings_.begin(), crossings_.end(),
                                 [](const Crossing &a, const Crossing &b) { return a.t == b.t; }),
                     crossings_.end());
}

// The instant the loop restarts at, at exactly `t`; null where none is.
const HeldInstant *CvodeSimulator::Impl::HeldFrames::instant_at(double t) const {
    auto it = std::lower_bound(crossings_.begin(), crossings_.end(), t,
                               [](const Crossing &one, double at) { return one.t < at; });
    return it != crossings_.end() && it->t == t ? it->instant : nullptr;
}

std::vector<CvodeSimulator::Impl::HeldFrames::Entry>
CvodeSimulator::Impl::HeldFrames::entries_at(double t) const {
    const ComovingFrames &frames = sens_.comoving;
    std::vector<Entry> out(static_cast<std::size_t>(sens_.n_p));
    const HeldInstant *in = frames.enabled ? instant_at(t) : nullptr;
    if (in == nullptr)
        return out;
    for (int c = 0; c < sens_.n_p; ++c) {
        const int param = sens_.plist[static_cast<std::size_t>(c)];
        for (const HeldFlip &fl : in->flips) {
            const double m = moves_of(fl, c);
            if (m == 0.0 || !std::isfinite(m))
                continue;
            for (int k = 0; k < 64; ++k) {
                double shift = 0.0;
                const int case_idx =
                    impl_.codegen_comoving_case_fn(param, k, frames.param_values, &shift);
                if (case_idx < 0)
                    break;
                if (!same_rate(shift, m))
                    continue;
                const int doing =
                    impl_.codegen_comoving_approach_fn != nullptr
                        ? impl_.codegen_comoving_approach_fn(case_idx, frames.param_values)
                        : 0;
                if ((doing & kComovingIdle) != 0)
                    continue;
                out[static_cast<std::size_t>(c)] = {case_idx, shift};
                break;
            }
            if (out[static_cast<std::size_t>(c)].case_idx >= 0)
                break;
        }
    }
    return out;
}

// Every frame's column moves the crossings of `in` at its frame's own c:
// the frames run on to it (run()'s comoving_frames_own_next).
bool CvodeSimulator::Impl::HeldFrames::own_next(const HeldInstant &in) const {
    const ComovingFrames &frames = sens_.comoving;
    for (int c = 0; c < sens_.n_p; ++c) {
        if (frames.plist[static_cast<std::size_t>(c)] < 0)
            continue;
        const double rate = frames.c[static_cast<std::size_t>(c)];
        if (std::none_of(in.flips.begin(), in.flips.end(), [&](const HeldFlip &fl) {
                return fl.in_rhs && same_rate(rate, moves_of(fl, c));
            }))
            return false;
    }
    return true;
}

// The frame each parameter column enters ahead of the crossings of `in`:
// one of its parameter's cases whose c is the rate it moves one of them
// at, approached through a singular power (run()'s comoving_enter_ahead).
// With `frames_end` false, a column already in that frame stays in it and
// is not counted.
std::vector<CvodeSimulator::Impl::HeldFrames::Entry>
CvodeSimulator::Impl::HeldFrames::ahead_of(const HeldInstant &in, bool frames_end) const {
    const ComovingFrames &frames = sens_.comoving;
    std::vector<Entry> out(static_cast<std::size_t>(sens_.n_p));
    if (impl_.codegen_comoving_approach_fn == nullptr)
        return out;
    for (int c = 0; c < sens_.n_p; ++c) {
        const int param = sens_.plist[static_cast<std::size_t>(c)];
        bool settled = false;
        for (const HeldFlip &fl : in.flips) {
            const double m = moves_of(fl, c);
            if (m == 0.0 || !std::isfinite(m))
                continue;
            for (int k = 0; k < 64 && !settled; ++k) {
                double shift = 0.0;
                const int case_idx =
                    impl_.codegen_comoving_case_fn(param, k, frames.param_values, &shift);
                if (case_idx < 0)
                    break;
                if ((impl_.codegen_comoving_approach_fn(case_idx, frames.param_values) &
                     kComovingApproached) == 0 ||
                    !same_rate(shift, m))
                    continue;
                settled = true;
                if (!frames_end && frames.plist[static_cast<std::size_t>(c)] == case_idx)
                    break; // in that frame, and staying in it
                out[static_cast<std::size_t>(c)] = {case_idx, shift};
            }
            if (settled)
                break;
        }
    }
    return out;
}

void CvodeSimulator::Impl::HeldFrames::plan_stop(double from) {
    stop_ = std::numeric_limits<double>::quiet_NaN();
    ahead_ = nullptr;
    if (!sens_.comoving.enabled || sens_.n_p <= 0)
        return;
    auto next = std::find_if(crossings_.begin(), crossings_.end(), [from](const Crossing &c) {
        return c.t > from && !one_switch_instant(c.t, from);
    });
    if (next == crossings_.end())
        return; // the frames run to the end
    const double to = next->t;
    const HeldInstant *instant = next->instant;
    const bool leaves = any() && !(instant != nullptr && own_next(*instant));
    const bool ahead = instant != nullptr && enters(ahead_of(*instant, leaves));
    if (ahead && to - from < kComovingMinStretch * std::numeric_limits<double>::epsilon() *
                                 std::max(std::fabs(to), 1.0)) {
        std::ostringstream msg;
        msg << "Forward sensitivity: the run restarts at t=" << std::setprecision(17) << from
            << ", " << (to - from)
            << " before a switch time a requested parameter moves, which a rate "
               "law approaches as a power. A sensitivity column cannot be carried "
               "that close to such an edge: its forcing is unbounded there. "
               "Separate the two times, or drop the parameters that move "
               "the window from sensitivity_params.";
        throw SensitivityRefusedForParameters(msg.str());
    }
    if (!leaves && !ahead)
        return;
    const double at = to - kComovingEntryFraction * (to - from);
    if (!(at > from) || one_switch_instant(at, from) || one_switch_instant(at, to))
        return; // no room for a stop: the frames run on to the crossing
    stop_ = at;
    ahead_ = ahead ? instant : nullptr;
}

std::vector<CvodeSimulator::Impl::HeldFrames::Entry> CvodeSimulator::Impl::HeldFrames::take_stop() {
    stop_ = std::numeric_limits<double>::quiet_NaN();
    const HeldInstant *ahead = std::exchange(ahead_, nullptr);
    return ahead != nullptr ? ahead_of(*ahead, true) : std::vector<Entry>{};
}

void CvodeSimulator::Impl::HeldFrames::leave() {
    ComovingFrames &frames = sens_.comoving;
    if (!frames.enabled)
        return;
    std::fill(frames.plist.begin(), frames.plist.end(), -1);
    std::fill(frames.c.begin(), frames.c.end(), 0.0);
    frames.n_active = 0;
}

bool CvodeSimulator::Impl::HeldFrames::enters(const std::vector<Entry> &entries) {
    return std::any_of(entries.begin(), entries.end(),
                       [](const Entry &e) { return e.case_idx >= 0; });
}

void CvodeSimulator::Impl::HeldFrames::enter(const std::vector<Entry> &entries,
                                             const std::vector<double> &f) {
    ComovingFrames &frames = sens_.comoving;
    for (int c = 0; c < static_cast<int>(entries.size()); ++c) {
        const Entry &e = entries[static_cast<std::size_t>(c)];
        if (e.case_idx < 0)
            continue;
        frames.plist[static_cast<std::size_t>(c)] = e.case_idx;
        frames.c[static_cast<std::size_t>(c)] = e.c;
        ++frames.n_active;
    }
    for (int c = 0; c < sens_.n_p; ++c) {
        if (frames.plist[static_cast<std::size_t>(c)] < 0)
            continue;
        const double rate = frames.c[static_cast<std::size_t>(c)];
        double *col = N_VGetArrayPointer(sens_.yS[c]);
        for (int i = 0; i < n_; ++i)
            if (!frames.clock_row[static_cast<std::size_t>(i)])
                col[i] += rate * f[static_cast<std::size_t>(i)];
    }
}

void CvodeSimulator::Impl::HeldFrames::shift(double *cols, const std::vector<double> &f,
                                             double sign) const {
    const ComovingFrames &frames = sens_.comoving;
    for (int c = 0; c < sens_.n_p; ++c) {
        if (frames.plist[static_cast<std::size_t>(c)] < 0)
            continue;
        const double rate = sign * frames.c[static_cast<std::size_t>(c)];
        double *col = cols + static_cast<std::size_t>(c) * static_cast<std::size_t>(n_);
        for (int i = 0; i < n_; ++i)
            if (!frames.clock_row[static_cast<std::size_t>(i)])
                col[i] += rate * f[static_cast<std::size_t>(i)];
    }
}

bool CvodeSimulator::Impl::HeldFrames::owns(int column, double rate) const {
    const ComovingFrames &frames = sens_.comoving;
    if (!frames.enabled || column < 0 || column >= sens_.n_p)
        return false;
    const auto c = static_cast<std::size_t>(column);
    return c < frames.plist.size() && c < frames.c.size() && frames.plist[c] >= 0 &&
           same_rate(frames.c[c], rate);
}

// ─── HeldColumnStart ────────────────────────────────────────────────────────

bool HeldColumnStart::set(double t, double u, const double *x, const double *s, const double *fs,
                          double off, std::exception_ptr refusal) {
    if (!wired())
        return false;
    const std::size_t m = static_cast<std::size_t>(n_) * static_cast<std::size_t>(nc_);
    drop();
    limit_.cols_active = true;
    limit_.cols_t = t;
    limit_.cols_u = u;
    limit_.cols_x.assign(x, x + n_);
    limit_.cols_s.assign(s, s + m);
    limit_.cols_fs.assign(fs, fs + m);
    limit_.cols_off = off;
    limit_.cols_refusal = std::move(refusal);
    limit_.cols_steps = 0;
    return true;
}

bool HeldColumnStart::open(double t, double u, const double *x,
                           const Integrator::ColumnsOpening &opening, std::exception_ptr refusal) {
    if (!wired())
        return false;
    drop();
    limit_.cols_t = t;
    limit_.cols_u = u;
    limit_.cols_x.assign(x, x + n_);
    limit_.cols_window = opening.window;
    limit_.cols_on = opening.on;
    limit_.cols_fs = opening.at_start;
    limit_.cols_end = opening.at_end;
    limit_.cols_x_end = opening.x_end;
    limit_.cols_s_end = opening.s_end;
    limit_.cols_s_start = opening.s_start;
    limit_.cols_powers = opening.powers;
    limit_.cols_past = opening.past;
    limit_.cols_off = opening.off;
    limit_.cols_refusal = std::move(refusal);
    limit_.cols_steps = 0;
    return true;
}

void HeldColumnStart::go_on_from_the_end(double *x, std::vector<double> &s) const {
    std::copy(limit_.cols_x_end.begin(), limit_.cols_x_end.end(), x);
    for (std::size_t k = 0; k < s.size(); ++k)
        if (limit_.cols_on[k])
            s[k] = limit_.cols_s_end[k];
}

void HeldColumnStart::drop() {
    limit_.cols_active = false;
    limit_.cols_window = 0.0;
    limit_.cols_refusal = nullptr;
    limit_.cols_species.clear();
}

bool HeldColumnStart::watch(double t, double u, const double *x, const std::vector<int> &species,
                            std::exception_ptr refusal) {
    if (!wired())
        return false;
    // A start set for this point (set(), or a watch for another surface) keeps its own
    // right-hand side and refusal.
    if (!((limit_.cols_active || limit_.cols_window > 0.0 || limit_.cols_refusal) &&
          limit_.cols_t == t && std::equal(x, x + n_, limit_.cols_x.begin()))) {
        drop();
        limit_.cols_t = t;
        limit_.cols_u = u;
        limit_.cols_x.assign(x, x + n_);
        limit_.cols_refusal = std::move(refusal);
        limit_.cols_steps = 0;
    }
    auto &watched = limit_.cols_species;
    for (const int i : species)
        if (i >= 0 && i < n_ && std::find(watched.begin(), watched.end(), i) == watched.end())
            watched.push_back(i);
    return true;
}

void HeldColumnStart::restarted(double t, const double *x, const double *s) {
    if (!limit_.cols_active && !(limit_.cols_window > 0.0) && !limit_.cols_refusal)
        return;
    const auto &from = limit_.cols_s_start;
    const bool other_columns =
        limit_.cols_window > 0.0 && s != nullptr && !std::equal(from.begin(), from.end(), s);
    if (limit_.cols_t != t || !std::equal(x, x + n_, limit_.cols_x.begin()) || other_columns)
        drop();
}

void HeldColumnStart::refuse_if_unresolved() const {
    if (limit_.cols_refusal)
        std::rethrow_exception(limit_.cols_refusal);
}

void HeldColumnStart::stepped(const double *x) {
    if (!limit_.cols_refusal)
        return;
    double scale = 1.0;
    double moved = 0.0;
    const auto look = [&](int i) {
        const double start = limit_.cols_x[static_cast<std::size_t>(i)];
        scale = std::max(scale, std::fabs(start));
        moved = std::max(moved, std::fabs(x[i] - start));
    };
    if (limit_.cols_species.empty())
        for (int i = 0; i < n_; ++i)
            look(i);
    else
        for (const int i : limit_.cols_species)
            look(i);
    if (moved >= std::ldexp(scale, -20))
        limit_.cols_refusal = nullptr;
    else if (++limit_.cols_steps > kColumnStartSteps)
        refuse_if_unresolved();
}

// ─── HeldColumns ────────────────────────────────────────────────────────────

// The columns start as the seed setup_forward_sensitivities gave CVODES.
CvodeSimulator::Impl::HeldColumns::HeldColumns(Impl &impl, const HeldSolver &solver,
                                               SensitivityState &sens, const HeldPlan &plan,
                                               double t0, std::vector<double> rungs,
                                               double last_moving_instant)
    : impl_(impl), solver_(solver), sens_(sens), n_(impl.model.n_species()), nc_(sens.n_total),
      frames_(impl, sens, plan, t0), rungs_(std::move(rungs)),
      last_moving_instant_(last_moving_instant) {
    from_cvodes(cols_);
}

void CvodeSimulator::Impl::HeldColumns::to_cvodes() {
    for (int c = 0; c < nc_; ++c)
        std::copy(cols_.begin() + static_cast<std::ptrdiff_t>(c) * n_,
                  cols_.begin() + static_cast<std::ptrdiff_t>(c + 1) * n_,
                  N_VGetArrayPointer(sens_.yS[c]));
}

void CvodeSimulator::Impl::HeldColumns::from_cvodes(std::vector<double> &out) {
    out.resize(static_cast<std::size_t>(n_) * static_cast<std::size_t>(nc_));
    for (int c = 0; c < nc_; ++c) {
        const double *col = N_VGetArrayPointer(sens_.yS[c]);
        std::copy(col, col + n_, out.begin() + static_cast<std::ptrdiff_t>(c) * n_);
    }
}

// f at (t, x) on the branches set now, as the loop's own evaluation reads it, so that S
// read out of V and the jump the loop takes from that agree.
void CvodeSimulator::Impl::HeldColumns::f_at(double t, const double *x, std::vector<double> &f) {
    f.resize(static_cast<std::size_t>(n_));
    impl_.restore_nominal_params(sens_);
    derivs_as_stepped(solver_.data, t, x, f.data());
}

namespace {

// Never recorded as the zeros a buffer starts as (issue #1301).
[[noreturn]] void refuse_unread_columns(double t, int flag) {
    std::ostringstream msg;
    msg << "CVODES could not read the sensitivities at t=" << std::setprecision(17) << t
        << ", flag " << flag << ": its interpolation does not reach that time.";
    throw std::runtime_error(msg.str());
}

} // namespace

// What CVODES has of the columns at `u`, inside the window of an opening, as they are there
// (HeldRestartLimit::read_column). One in a frame does not go along the opening's line.
void CvodeSimulator::Impl::HeldColumns::past_an_opening(double u) {
    const HeldRestartLimit *limit = solver_.data.held_restart_limit;
    if (limit == nullptr || !(limit->cols_window > 0.0))
        return;
    const ComovingFrames &frames = sens_.comoving;
    for (int c = 0; c < nc_; ++c) {
        const auto uc = static_cast<std::size_t>(c);
        if (!frames.enabled || uc >= frames.plist.size() || frames.plist[uc] < 0)
            limit->read_column(u, n_, c, N_VGetArrayPointer(sens_.yS[c]));
    }
}

// Read from CVODES' interpolant as run() reads a row's. CVODES' own array is left holding
// them, as run() leaves it, for the error floor's refresh and the carried seed.
const double *CvodeSimulator::Impl::HeldColumns::read(double u, const double *x) {
    if (read_at_ == u)
        return cols_.data();
    const int flag = CVodeGetSensDky(solver_.mem, static_cast<sunrealtype>(u), 0, sens_.yS.arr);
    if (flag != CV_SUCCESS)
        refuse_unread_columns(time_of(u), flag);
    past_an_opening(u);
    from_cvodes(cols_);
    if (frames_.any()) {
        f_at(time_of(u), x, f_scratch_);
        frames_.shift(cols_.data(), f_scratch_, -1.0);
    }
    read_at_ = u;
    return cols_.data();
}

void CvodeSimulator::Impl::HeldColumns::read_on_step(double u, const double *x,
                                                     std::vector<double> &out) {
    int flag = CVodeGetSensDky(solver_.mem, static_cast<sunrealtype>(u), 0, sens_.yS.arr);
    if (flag != CV_SUCCESS) {
        sunrealtype t_s = 0.0;
        flag = CVodeGetSens(solver_.mem, &t_s, sens_.yS.arr);
    }
    if (flag != CV_SUCCESS)
        refuse_unread_columns(time_of(u), flag);
    past_an_opening(u);
    from_cvodes(out);
    if (frames_.any()) {
        f_at(time_of(u), x, f_scratch_);
        frames_.shift(out.data(), f_scratch_, -1.0);
    }
}

void CvodeSimulator::Impl::HeldColumns::take(double u, std::vector<double> s) {
    cols_ = std::move(s);
    read_at_ = u;
}

void CvodeSimulator::Impl::HeldColumns::leave_frames() {
    frames_.leave();
    to_cvodes();
}

// As run() refuses a restart too soon after the crossing its frames
// were entered at (kComovingMinStretch).
void CvodeSimulator::Impl::HeldColumns::hand_over(double t, const double *x, const double *s) {
    if (s != nullptr && s != cols_.data())
        std::copy(s, s + cols_.size(), cols_.begin());
    if (frames_.any())
        impl_.comoving_check_age(sens_, t);
    leave_frames();
    const std::vector<HeldFrames::Entry> entries = frames_.entries_at(t);
    if (!HeldFrames::enters(entries))
        return;
    std::vector<double> f;
    f_at(t, x, f);
    frames_.enter(entries, f);
    sens_.comoving.t_entry = t;
    sens_.comoving.f_entry_after = f;
    sens_.comoving.f_entry_instant = f;
}

void CvodeSimulator::Impl::HeldColumns::hand_over_at_frame_stop(double t, const double *x) {
    if (frames_.any())
        impl_.comoving_check_age(sens_, t);
    leave_frames();
    const std::vector<HeldFrames::Entry> entries = frames_.take_stop();
    if (entries.empty())
        return;
    std::vector<double> f;
    f_at(t, x, f);
    frames_.enter(entries, f);
}

void CvodeSimulator::Impl::HeldColumns::hold(double u) {
    if (CVodeGetSensDky(solver_.mem, static_cast<sunrealtype>(u), 0, sens_.yS.arr) != CV_SUCCESS) {
        sunrealtype t_s = 0.0;
        CVodeGetSens(solver_.mem, &t_s, sens_.yS.arr);
    }
}

void CvodeSimulator::Impl::HeldColumns::reinit(double t) {
    const int flag = CVodeSensReInit(solver_.mem, sens_.method, sens_.yS.arr);
    if (flag != CV_SUCCESS)
        throw std::runtime_error("CVodeSensReInit failed at the held run's restart at t = " +
                                 std::to_string(t) + ": flag " + std::to_string(flag));
}

bool CvodeSimulator::Impl::HeldColumns::flows(double t, const double *x, const double *f_read_at,
                                              double *f, const double *s, double *fs) {
    const CvodeUserData &data = solver_.data;
    if (data.codegen_sens_fn == nullptr || data.codegen_param_values == nullptr)
        return false;
    CodegenSensUserDataForSO so_data;
    so_data.param_values = data.codegen_param_values;
    so_data.plist = data.codegen_plist;
    so_data.n_sens = data.codegen_n_sens;
    const auto n = static_cast<std::size_t>(n_);
    const std::vector<HeldFrames::Entry> entries = frames_.entries_at(t);
    std::vector<int> cases(static_cast<std::size_t>(nc_), -1);
    CodegenSensUserDataForSO so_comoving = so_data;
    so_comoving.plist = cases.data();
    std::vector<double> xs(x, x + n_);
    std::vector<double> x_of_f(f_read_at, f_read_at + n_);
    std::vector<double> tmp1(n, 0.0);
    std::vector<double> tmp2(n, 0.0);
    for (std::size_t c = 0; c < static_cast<std::size_t>(nc_); ++c) {
        std::vector<double> sc(s + c * n, s + (c + 1) * n);
        const bool in_frame = c < entries.size() && entries[c].case_idx >= 0;
        if (in_frame) {
            for (std::size_t i = 0; i < n; ++i)
                if (!sens_.comoving.clock_row[i])
                    sc[i] += entries[c].c * f[i];
            cases[c] = entries[c].case_idx;
        }
        const auto fn = in_frame ? data.codegen_sens_comoving_fn : data.codegen_sens_fn;
        double *col = fs + c * n;
        const auto read_at = [&](std::vector<double> &state) {
            if (fn(nc_, t, state.data(), f, static_cast<int>(c), sc.data(), col,
                   in_frame ? &so_comoving : &so_data, tmp1.data(), tmp2.data()) != 0)
                std::fill(col, col + n, std::numeric_limits<double>::quiet_NaN());
        };
        read_at(xs);
        if (f_read_at != x && !std::all_of(col, col + n, [](double v) { return std::isfinite(v); }))
            read_at(x_of_f);
    }
    return true;
}

std::vector<char> CvodeSimulator::Impl::HeldColumns::in_frames(double t) const {
    const std::vector<HeldFrames::Entry> entries = frames_.entries_at(t);
    if (!HeldFrames::enters(entries))
        return {};
    // Only a parameter's column enters a frame. The initial values' columns follow them.
    std::vector<char> in(static_cast<std::size_t>(nc_), 0);
    std::transform(entries.begin(), entries.end(), in.begin(),
                   [](const HeldFrames::Entry &e) { return static_cast<char>(e.case_idx >= 0); });
    return in;
}

bool CvodeSimulator::Impl::HeldColumns::rung_before(double u) const {
    if (rung_ >= rungs_.size())
        return false;
    sunrealtype tn = 0.0;
    double next_h = 0.0;
    CVodeGetCurrentTime(solver_.mem, &tn);
    CVodeGetCurrentStep(solver_.mem, &next_h);
    return static_cast<double>(tn) + std::abs(next_h) < u - 1e-15;
}

void CvodeSimulator::Impl::HeldColumns::climb_to(double t) {
    const std::size_t from = rung_;
    skip_rungs_to(t);
    sunrealtype t_tmp = 0.0;
    if (rung_ != from && CVodeGetSens(solver_.mem, &t_tmp, sens_.yS.arr) == CV_SUCCESS)
        impl_.refresh_sens_error_floor(solver_.mem, t, solver_.y, solver_.data, sens_, n_);
}

void CvodeSimulator::Impl::HeldColumns::took_single_step(double u_before, double u) {
    if (u <= u_before || ++single_steps_ >= impl_.max_steps)
        rung_ = rungs_.size();
    else
        climb_to(time_of(u));
}

} // namespace bngsim
