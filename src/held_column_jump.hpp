// What a held run with sensitivity columns does to them where its switches change: their jump
// (contract G5, G7 step 6), how fast each crossing moves, and whether the order of two matters
// (contract D12, D15).

#pragma once

#include "bngsim/held.hpp"
#include "crossing_record.hpp"
#include "held_engine.hpp"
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

// The τ of flip `fl` in column `j`: 0 where the plan gives none.
double tau_of(const HeldFlip &fl, int j);

// How fast flip `fl`'s crossing moves in column `j`, bends too: 0 where the
// plan gives none.
double moves_of(const HeldFlip &fl, int j);

// How fast its crossing moves, a jump's or a bend's: in column `j`, and in each of the `nc`.
double flip_rate_for_col(const HeldFlip &fl, int j);
std::vector<double> speeds_of(const HeldFlip &fl, int nc);

// Whether a rooted slot jumps the system, and does not bend it. `surface` is its own, or -1.
bool slot_jumps(const HeldPlan &plan, int surface, int slot);

// The columns' jump at one instant (G5, G7 step 6, D12).
class Jump {
  public:
    Jump(Integrator &integ, Host &host, const HeldInstant &in)
        : integ_(integ), host_(host), in_(in), n_(static_cast<std::size_t>(integ.size())),
          nc_(integ.columns()) {}

    bool any() const;
    void before(double t, const double *x);
    void seed(const std::vector<double> &s_before, const std::vector<double> &f_before,
              const std::vector<double> &old_vals);
    std::vector<double> after(double t, const double *x, const std::vector<double> &f_after,
                              const std::vector<int> &extra_at_a_tie = {},
                              const std::vector<int> &extra_no_tau = {});

  private:
    double jump_tau(const HeldFlip &fl, int j) const;
    std::vector<double> step(const double *s, const std::vector<double> &f_a,
                             const std::vector<double> &f_b, double tau) const;
    bool flows_on(double t, const double *x, const std::vector<std::size_t> &on,
                  std::vector<double> &f);
    bool both_orders(double t, const double *x, const double *s,
                     const std::map<double, std::vector<std::size_t>> &groups,
                     const std::vector<double> &f_after, std::vector<double> &got);
    Integrator &integ_;
    Host &host_;
    const HeldInstant &in_;
    std::size_t n_;
    int nc_;
    std::vector<double> s_before_;
    std::vector<double> f_before_;
    std::vector<double> old_;
    std::map<std::vector<std::size_t>, std::vector<double>> partial_;
};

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

// Whether two τ values agree to within rounding.
bool taus_agree(double a, double b);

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

// Evaluates g_x, g_t, g_p, gdot_before, checks exact & curvature/cubic-touch
// grazing (#2055 comment 2 items 1 & 3), and computes τ = -(g_p + g_x·s⁻)/ġ⁻.
RootTauInfo compute_root_tau(Integrator &integ, Host &host, const HeldPlan &plan, int surface,
                             bool grazing_near_miss, double t, double t_span, const double *x,
                             const std::vector<double> &s_before,
                             const std::vector<double> &f_before,
                             const std::vector<double> &f_before_scale,
                             const std::vector<std::size_t> &f_before_terms);

// Saved record of a recently applied instant/root batch for D15 near-tie checks.
struct RecentBatch {
    bool valid = false;
    double t = 0.0;
    double band = 0.0;
    std::vector<HeldFlip> orig_flips;
    std::vector<HeldFlip> new_flips;
    std::vector<int> surfaces; // empty for scheduled instants
};

// The last instant an event fired at, for the D15 checks on an instant close after it.
struct RecentEventBatch {
    bool valid = false;
    double t = 0.0;
    double band = 0.0;
    std::vector<double> x_before;
    std::vector<double> x_after;
    std::vector<double> tau; // length nc
    std::vector<crossing::Fire> fires;
};

// How fast column `j` moves the switches of one instant whose crossings the run knows: those the
// plan schedules that the system reads, and the surfaces hit. `ambiguous` where they move apart.
double tau_of_crossings(const std::vector<HeldFlip> &scheduled,
                        const std::map<int, RootTauInfo> &hit_taus, int j, bool &ambiguous);

// The columns whose crossings are in a different order at a changed parameter,
// at surfaces another switch's flip moved (RootSettleInfo::moved_off,
// moved_onto): one hit whose own crossing moves apart from that flip's crosses
// alone for as long, and so does one the flip leaves on a boundary that moves
// apart from it (contract D12). `driving_tau(j, ambiguous)` is the flip's.
void check_moved_surfaces(Integrator &integ, Host &host, const HeldPlan &plan, double t,
                          double t_span, const double *x, const RootSettleInfo &info,
                          const std::map<int, RootTauInfo> &hit_taus,
                          const std::vector<double> &s_before, const std::vector<double> &f_before,
                          const std::vector<double> &f_before_scale,
                          const std::vector<std::size_t> &f_before_terms,
                          const std::function<double(int, bool &)> &driving_tau,
                          std::vector<int> &at_a_tie);

// Tests whether flipping two disjoint sets of flips (cur_orig/cur_new vs
// nbr_orig/nbr_new) commutes in f(t, x) and does not couple into each other's
// rooted surface normal speeds. Adds order-dependent columns to `at_a_tie`.
void check_d15_pair(Integrator &integ, Host &host, const HeldPlan &plan, double t, const double *x,
                    const std::vector<HeldFlip> &cur_orig, const std::vector<HeldFlip> &cur_new,
                    const std::vector<int> &cur_surfaces, const std::vector<HeldFlip> &nbr_orig,
                    const std::vector<HeldFlip> &nbr_new, const std::vector<int> &nbr_surfaces,
                    std::vector<int> &at_a_tie);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
