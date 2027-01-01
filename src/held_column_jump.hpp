// What a held run with sensitivity columns does to them where its switches change: their jump
// (contract G5, G7 step 6), and how fast each crossing moves.

#pragma once

#include "bngsim/held.hpp"
#include "crossing_record.hpp"
#include "held_engine.hpp"
#include "held_order.hpp"
#include "held_settle.hpp"
#include "integrator.hpp"

#include <cstddef>
#include <functional>
#include <map>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// Whether the flips of the instant at `t` move a column: one has a τ there, or a crossing its
// comoving frame moves with.
bool moves_columns(const Integrator &integ, double t, const std::vector<HeldFlip> &flips);

// Where switches flip. Of a crossing on the run's start, a run sees only the parameter values that
// move it past the start: with the others it is over before the run begins, and changes nothing. A
// crossing at the time of the event that sets its switch's time is the same. Gone over: as on the
// way, where the caller notes which columns are one-sided.
enum class FlipsAt { kOnTheWay, kStart, kGoneOver };

// The columns' jump where switches flip and no event fires (G5, G7 step 6, D12, D20).
//
// A column that moves the crossings of an instant apart puts them in one order where its parameter
// increases, and in the other where it decreases. Where the two leave it different, its slope has
// two sides. Where all are crossings of the time or of a counter clock, whose times are known on
// each side, it takes the side of its parameter increasing, and is noted as one-sided. The time
// the state crosses at can itself turn on the order, and that column is refused.
class Jump {
  public:
    // `s_before` and `f_before` are the columns and the flows on the branches before `flips`.
    Jump(Integrator &integ, Host &host, const Flips &flips, const std::vector<double> &s_before,
         const std::vector<double> &f_before, FlipsAt place = FlipsAt::kOnTheWay)
        : integ_(integ), host_(host), flips_(flips), n_(static_cast<std::size_t>(integ.size())),
          nc_(integ.columns()), s_before_(s_before), f_before_(f_before), place_(place) {}

    // The columns after, `f_after` the flows there. Refuses those with no derivative, the ones
    // listed among them, and names the slots `beside` with those that flip here.
    std::vector<double> after(double t, const double *x, const std::vector<double> &f_after,
                              const std::vector<int> &extra_at_a_tie,
                              const std::vector<int> &extra_no_tau,
                              const std::vector<int> &beside = {});

  private:
    std::vector<int> named(const std::vector<int> &beside) const;
    std::vector<double> step(const double *s, const std::vector<double> &f_a,
                             const std::vector<double> &f_b, double tau) const;
    bool flows_on(double t, const double *x, const std::vector<std::size_t> &on,
                  std::vector<double> &f);
    // The flips a column moves alike, by their τ in it.
    using Groups = std::map<double, std::vector<std::size_t>>;
    // The column `s` after `groups`, taken in the order they cross where its parameter increases,
    // or decreases. Empty where a flow between them is not finite. Each term it is summed from is
    // counted in `scale` and `terms`.
    std::vector<double> in_order(double t, const double *x, const double *s, const Groups &groups,
                                 const std::vector<double> &f_after, bool increasing,
                                 std::vector<double> &scale, std::vector<std::size_t> &terms);
    // How a column comes out of the two orders. Refused: neither gives it a value to take.
    enum class Sides { kSame, kApart, kRefused };
    Sides both_orders(double t, const double *x, const double *s, const Groups &groups,
                      const std::vector<double> &f_after, std::vector<double> &got);
    Integrator &integ_;
    Host &host_;
    const Flips &flips_;
    std::size_t n_;
    int nc_;
    const std::vector<double> &s_before_;
    const std::vector<double> &f_before_;
    const FlipsAt place_;
    std::map<std::vector<std::size_t>, std::vector<double>> partial_;
};

// The flows at (t, x) with the slots of `flips` at the values given, and every slot that follows
// from them. They are then set as `back` has them.
std::vector<double> flows_with(Integrator &integ, Host &host, double t, const double *x,
                               const std::vector<HeldFlip> &flips,
                               const std::vector<HeldFlip> &back);

// Issue #2377 (D8's owed case): at a restart (t, x) whose flows `f` are
// finite, a column whose right-hand side is not finite there while the column
// itself is, as d/dXth of (X - Xth)^0.9 on X = Xth, starts from its right-hand
// side read a small step along `f`, inside the branches just set. Writes those
// columns of `fs` and hands `fs` to the integrator for the restart, with the
// refusal D8 makes here, which the integrator raises where it cannot resolve
// the columns from that start. Leaves `fs` as it was where that read is not
// finite either, or the integrator cannot take it, and D8 refuses it as before.
void columns_inside(Integrator &integ, Host &host, double t, const double *x,
                    const std::vector<double> &f, const double *s, std::vector<double> &fs);

// Issue #2059: at a restart (t, x) on or just past a surface where an entry of
// the columns' right-hand side grows without bound and its integral does not,
// as a power of the time since with an exponent between -1 and 0, hands the
// integrator the straight line with that integral for the first moments past
// it, and writes its value at `t` in `fs`. d/dXth of (X - Xth)^p does, for p
// under 1. Leaves `fs` as it is where no entry grows so. False where one does
// and its integral cannot be told to the run's tolerance: `fs` is then infinite
// there, as it is on the surface, for D8 to refuse. `bend`: the run crossed the surface to
// get here, and the columns did not jump.
bool columns_opening(Integrator &integ, Host &host, double t, const double *x,
                     const std::vector<double> &f, const double *s, std::vector<double> &fs,
                     bool bend);

// Moves `x` along the gradient `gx`, by the species `sp`, onto the point of `surface` it is next
// to, and gives the residual there: 0 where it lands on it to the bit, NaN where the gradient shows
// no way.
double move_onto_surface(Host &host, int surface, double t, const std::vector<int> &sp,
                         const std::vector<double> &gx, std::vector<double> &x);

// Issue #2407: a state crossing can restart a few ulps past its surface
// rather than on it (an event earlier in the run moves the steps, and X -
// Xth lands at 2 ulps). Where the columns' right-hand side is not finite on
// the surface, as d/dXth of (X - Xth)^p for p < 1 on X = Xth, it is finite
// there but too large to resolve: CVODES takes steps too small to move the
// state, which pass its error test because the state does not move, and the
// columns drift over them with no warning.
// For each surface crossed at (t, x), on it or left behind by less than
// 2^-20 of its species' scale, reads the columns' right-hand side at the
// point of the surface a step along its gradient reaches (to the bit, or
// none is read), and where it is not finite there while the flows are,
// hands the integrator the refusal D8 makes there, as columns_inside does on
// the surface: the run that cannot leave this start is refused as one whose
// crossing lands on the surface is. Whether the run has left a start, on
// the surface or past it, is read on the species of the surfaces crossed.
void watch_columns_past_surfaces(Integrator &integ, Host &host, const HeldPlan &plan, double t,
                                 const double *x, const double *s,
                                 const std::vector<SettledSurface> &surfaces);

// Per-surface crossing-time information computed BEFORE flipping at a crossing.
struct RootTauInfo {
    int surface = -1;
    bool has_rhs_jump = false;
    bool reads_state = true;
    bool grazing = false;
    bool grazing_near_miss = false;
    double sigma_t = 0.0; // location uncertainty tol_g / |gdot_before|
    std::vector<int> sp;
    std::vector<double> gx;
    double gt = 0.0;
    std::vector<double> tau; // size nc; NaN for moving columns at a grazing jump
};

// A run with columns as it arrives at an instant, on the branches before it.
struct Arrival {
    double t = 0.0;
    double t_span = 1.0;
    std::vector<double> x;
    std::vector<double> s;
    std::vector<double> f; // the flows, with what their rounding is measured against
    std::vector<double> f_scale;
    std::vector<std::size_t> f_terms;
};

// Evaluates g_x, g_t, g_p, gdot_before, checks exact & curvature/cubic-touch
// grazing (#2055 comment 2 items 1 & 3), and computes τ = -(g_p + g_x·s⁻)/ġ⁻.
RootTauInfo compute_root_tau(Integrator &integ, Host &host, const HeldPlan &plan, int surface,
                             bool grazing_near_miss, const Arrival &at);

// The columns whose crossings are in a different order at a changed parameter,
// at surfaces another switch's flip moved (RootSettleInfo::moved_off,
// moved_onto): one hit whose own crossing moves apart from that flip's crosses
// alone for as long, and so does one the flip leaves on a boundary that moves
// apart from it (contract D12). `driving_tau(j, ambiguous)` is the flip's.
void check_moved_surfaces(Integrator &integ, Host &host, const HeldPlan &plan, const Arrival &at,
                          const RootSettleInfo &info, const std::map<int, RootTauInfo> &hit_taus,
                          const std::function<double(int, bool &)> &driving_tau,
                          std::vector<int> &at_a_tie);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
