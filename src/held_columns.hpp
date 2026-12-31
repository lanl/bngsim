// The forward-sensitivity columns of a held run (issues #2052 to #2055): the columns as
// the held loop reads and restarts them, the frames CVODES may carry them in, and the
// watch on a restart where their right-hand side is not finite.

#pragma once

#include "bngsim/held.hpp"
#include "cvode_impl.hpp"
#include "held_screen.hpp"

#include <cstddef>
#include <exception>
#include <limits>
#include <vector>

namespace bngsim {

// ─── The frames ─────────────────────────────────────────────────────────────
//
// A column whose crossing is the edge of a power that is singular there has a
// forcing no step resolves: ∂f/∂p unbounded past an opening edge, or before a
// closing one. As run() does (issue #545, see ComovingFrames), such a column
// is carried in a frame that moves with the edge, V = S + c·f with c the rate
// at which its parameter moves the crossing (HeldFlip::moves), and CVODES
// integrates V on the comoving right-hand side, whose forcing is bounded. The
// held loop never sees V. A column enters at a restart on an instant whose
// crossing it moves at one of its parameter's cases' c (the case's own c, the
// emitted number); ahead of a crossing whose approach is singular, at a stop
// of the integrator's own a sixteenth of the stretch short of it; and every
// frame is left at the next restart, or at such a stop short of a crossing
// that is not every frame's own. Those stops are restarts inside advance(),
// between the loop's: nothing flips there, and the loop is not told of them.
class CvodeSimulator::Impl::HeldFrames {
  public:
    HeldFrames(Impl &impl, SensitivityState &sens, const HeldPlan &plan, double t0);

    // The frame a parameter column enters: the case, and its c. No case: -1.
    struct Entry {
        int case_idx = -1;
        double c = 0.0;
    };

    bool any() const { return sens_.comoving.n_active > 0; }

    // The frame each parameter column enters at a restart at `t`: at an
    // instant, the first of its parameter's cases whose c is the rate one of
    // the instant's crossings moves at in it, and which is not idle (a case
    // whose every power closes there with an exponent of 1 or more), as
    // run()'s comoving_enter picks it.
    std::vector<Entry> entries_at(double t) const;

    // After a restart at `from` (run()'s comoving_ask): the stop the frames
    // need on the stretch to the next crossing, a sixteenth of it short of
    // that crossing. There every frame is left where the crossing is not
    // every frame's own, and a column enters ahead of the crossing where its
    // approach is singular and nothing else lies between.
    void plan_stop(double from);
    // That stop (NaN: none).
    double stop() const { return stop_; }
    // The stop is reached: the frames to enter there. None are where the stop only leaves.
    std::vector<Entry> take_stop();

    // Every frame left: the columns are plain.
    void leave();

    // Whether an entry of `entries` is a frame.
    static bool enters(const std::vector<Entry> &entries);
    // The columns that `entries` puts in a frame enter it against `f`, in
    // CVODES' array: V = S + c·f.
    void enter(const std::vector<Entry> &entries, const std::vector<double> &f);

    // cols += sign·c·f for each column in a frame, its clock rows left.
    void shift(double *cols, const std::vector<double> &f, double sign) const;

    // Whether column `column` is in a frame whose c is `rate`, as run()
    // matches a crossing to a frame.
    bool owns(int column, double rate) const;

  private:
    // A place the loop restarts at (see the constructor).
    struct Crossing {
        double t;
        const HeldInstant *instant; // null at a smooth pulse's stop alone
    };

    const HeldInstant *instant_at(double t) const;
    bool own_next(const HeldInstant &in) const;
    std::vector<Entry> ahead_of(const HeldInstant &in, bool frames_end) const;

    Impl &impl_;
    SensitivityState &sens_;
    int n_;
    std::vector<Crossing> crossings_;
    double stop_ = std::numeric_limits<double>::quiet_NaN();
    // The instant a column enters ahead of at the stop (null: the stop only leaves).
    const HeldInstant *ahead_ = nullptr;
};

// ─── A start where the columns' right-hand side is not finite ───────────────
//
// Issue #2377: the columns are started from inside the branch there, and issue #2407: a
// start just past such a surface is watched (Integrator::set_columns_start and
// watch_columns_start describe both). The start itself is in the run's HeldRestartLimit,
// where CVODES' right-hand side reads it. `u` is time `t` on the solver's clock.
class HeldColumnStart {
  public:
    HeldColumnStart(HeldRestartLimit &limit, const CvodeUserData &data, int n, int nc)
        : limit_(limit), data_(data), n_(n), nc_(nc) {}

    bool set(double t, double u, const double *x, const double *s, const double *fs, double off,
             std::exception_ptr refusal);
    bool open(double t, double u, const double *x, const Integrator::ColumnsOpening &opening,
              std::exception_ptr refusal);
    bool watch(double t, double u, const double *x, const std::vector<int> &species,
               std::exception_ptr refusal);
    // Where the opening's straight line ends, on the solver's clock; NaN with none.
    double opening_end() const {
        return limit_.cols_window > 0.0 ? limit_.cols_u + limit_.cols_window
                                        : std::numeric_limits<double>::quiet_NaN();
    }
    // How long the first step of a restart at `u` is to be, where a start is set for it; 0: as
    // CVODES would have it.
    double first_step(double u) const {
        return (limit_.cols_active || limit_.cols_window > 0.0) && limit_.cols_u == u
                   ? limit_.cols_off
                   : 0.0;
    }
    // There, the state and the columns the opening has.
    void go_on_from_the_end(double *x, std::vector<double> &s) const;
    // A restart at (t, x): a start set for that point stays for it (issue #2377), and so
    // does a watch on one (issue #2407). Any other is dropped, and so is an opening worked out
    // from other columns than `s`.
    void restarted(double t, const double *x, const double *s);
    // The solver's clock starts at 0 where it stood at `u`.
    void clock_restarted(double u) { limit_.cols_u -= u; }

    // Columns that CVODES fails on, or moves only by steps too small to move its clock, on
    // its way from such a start are not resolved at the tolerance. The run is refused as
    // it was before such a start.
    void refuse_if_unresolved() const;

    // After a step that moved the clock, at state `x`. A run that has moved its state 2^-20
    // of its scale from a start has left it, and the start's refusal is dropped. One still
    // short of that after kColumnStartSteps steps is held at the start by the columns'
    // singularity, in steps that move the clock but not the state, and is refused as before
    // such a start. (Runs that leave take a few hundred steps at most.) Where the start
    // names the species of its surface (issue #2407), only they count, at their own scale:
    // a large species the surface does not read would otherwise set a scale the run never
    // moves by.
    void stepped(const double *x);

  private:
    static constexpr long kColumnStartSteps = 10000;

    // The right-hand side reads the start only where this restart limit is wired in, as it
    // is in every held run; elsewhere D8 refuses the run at the surface.
    bool wired() const { return data_.held_restart_limit == &limit_; }

    // The start set, if any, is no longer read.
    void drop();

    HeldRestartLimit &limit_;
    const CvodeUserData &data_;
    int n_;
    int nc_;
};

// ─── The columns ────────────────────────────────────────────────────────────
//
// The columns are read at a row by CVodeGetSensDky, as run() reads them, and
// handed to CVODES with the state at a restart (CVodeSensReInit). Until the
// next step they are the ones handed: CVODES cannot interpolate before it has
// stepped. A column in a frame is read as S = V − c·f, against f on the
// branches V was integrated on; CVODES' own array (sens.yS) keeps V, as run()
// keeps it (comoving_read_plain). A time `u` is on the solver's clock (SolverClock).
class CvodeSimulator::Impl::HeldColumns {
  public:
    // `rungs`: the times the error floor is refreshed at (issue #177). run() takes none
    // while a switch time a column moves lies ahead, at `last_moving_instant` or before:
    // its approach is left to CVODES, under the tolerances it started on (see run(), on
    // the issue #48 stop).
    HeldColumns(Impl &impl, const HeldSolver &solver, SensitivityState &sens, const HeldPlan &plan,
                double t0, std::vector<double> rungs, double last_moving_instant);

    int count() const { return nc_; }
    SensitivityState &sens() const { return sens_; }
    HeldFrames &frames() { return frames_; }
    const HeldFrames &frames() const { return frames_; }

    // S as last read or handed.
    const double *data() const { return cols_.data(); }
    // S at `u`, where the state is `x`: read from CVODES, once a time.
    const double *read(double u, const double *x);
    // CVODES has moved: the next read() reads.
    void unread() { read_at_ = std::numeric_limits<double>::quiet_NaN(); }
    // S at `u` on the last step, where the state is `x`, into `out`.
    void read_on_step(double u, const double *x, std::vector<double> &out);
    // S at `u` is `s`.
    void take(double u, std::vector<double> s);

    // The columns for a restart at (t, x): `s`, S there (null: as they are), in CVODES'
    // array, in the frames that `t` calls for.
    void hand_over(double t, const double *x, const double *s);
    // As hand_over(), at the frames' own stop at `t`, with S as read there.
    void hand_over_at_frame_stop(double t, const double *x);
    // CVODES' own array at `u` on the last step, in the frames they are in.
    void hold(double u);
    // CVODES' array gets S, and every frame is left.
    void leave_frames();
    // CVODES' columns restart with its state.
    void reinit(double t);

    // The columns' right-hand side at (t, x) with S, by the compiled sensitivity
    // right-hand side, called as CVODES calls it. Where the run has none, CVODES
    // differences the flow inside its own steps, and there is none to give: false. It is
    // as a restart at (t, x) would integrate them: a column that enters a frame there,
    // V = S + c·f, by the comoving right-hand side. `f` is the flow there, read at the state
    // `f_read_at`: `x`, or `x` with what the solver's error left below 0 taken as 0, where a
    // column that is not finite at `x` is read too.
    bool flows(double t, const double *x, const double *f_read_at, double *f, const double *s,
               double *fs);
    std::vector<char> in_frames(double t) const;

    // The rungs of the error floor's ladder. Whether they are taken from `t` on:
    bool ladder_open(double t) const { return !(t < last_moving_instant_); }
    void skip_rungs_to(double t) {
        while (rung_ < rungs_.size() && rungs_[rung_] <= t + 1e-15)
            ++rung_;
    }
    // Whether a rung is left, and a step from here falls short of `u`.
    bool rung_before(double u) const;
    // The floor is refreshed where a rung was passed on the way to `t`.
    void climb_to(double t);
    // A single step on the way to a rung has gone from `u_before` to `u`. As run(): a step
    // that bought nothing, or a max_steps batch of single steps, ends the ladder.
    void took_single_step(double u_before, double u);

  private:
    void f_at(double t, const double *x, std::vector<double> &f);
    void to_cvodes();
    void from_cvodes(std::vector<double> &out);
    void past_an_opening(double u);
    double time_of(double u) const { return solver_.data.clock.time(u); }

    Impl &impl_;
    const HeldSolver solver_;
    SensitivityState &sens_;
    int n_;
    int nc_;
    HeldFrames frames_;
    std::vector<double> cols_;
    // The time cols_ was last read from CVODES at, on its clock.
    double read_at_ = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> f_scratch_;
    std::vector<double> rungs_;
    std::size_t rung_ = 0;
    int single_steps_ = 0;
    double last_moving_instant_;
};

} // namespace bngsim
