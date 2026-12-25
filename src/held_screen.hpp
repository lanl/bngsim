// What a held run sees of its roots on CVODES' last step (contract D14, G3, G7): the
// values of the root functions, read on the step's own interpolant, and the crossings
// among them that CVODES' root finder does not report.

#pragma once

#include "cvode_impl.hpp"
#include "held_roots.hpp"
#include "integrator.hpp"

#include <limits>
#include <optional>
#include <vector>

namespace bngsim {

// The CVODES instance a held run steps, and the settings it was built with. A plain run's
// is the warm cache's, a sensitivity run's its own.
struct HeldSolver {
    void *mem;
    SUNContext ctx;
    N_Vector y;
    SUNLinearSolver ls;
    CvodeUserData &data;
    // What a compiled right-hand side reads the parameters from.
    std::vector<double> &codegen_param_buf;
    double rtol;
    double atol;
    const std::vector<double> &atol_v;
    // How many steps in a row may leave the time where it is.
    int max_steps;
};

// The roots of a run, watched step by step. CVODES finds a root whose function has changed
// sign between the two ends of a step. This finds what it does not: a pair of crossings
// inside one step, by reading every function at kHeldScreenPoints points of the step and
// going down each dip between them; a function that starts the step at zero and leaves it
// for the side its branch does not hold; and, in a run with sensitivity columns, a surface
// that jumps and that the run touches to within the tolerance without crossing, where the
// columns have no answer.
class CvodeSimulator::Impl::HeldStepScreen {
  public:
    // `sens`: the run's columns, null in a plain run.
    HeldStepScreen(Impl &impl, const HeldSolver &solver, HeldRootRuntime &roots,
                   const SensitivityState *sens);

    // The earliest crossing found, with every other one within the root tolerance of it.
    struct Found {
        double t = std::numeric_limits<double>::infinity();
        std::vector<RootHit> hits;
        bool any() const { return !hits.empty(); }
    };

    // The functions' values at the start of the stretch to be screened, and at its end.
    void start_at(double t, const double *x) { eval(t, x, g_start_); }
    void end_at(double t, const double *x) { eval(t, x, g_end_); }
    // Whether the stretch carried a switch surface further across, to the side the branch
    // held does not have.
    bool went_further_across() const { return roots_.goes_on_across(g_start_, g_end_); }
    // The end of the stretch screened becomes the start of the next.
    void move_on() { g_start_ = g_end_; }

    // The crossings between `t_a`, where start_at() read the functions, and `t_b`, where
    // end_at() did, both on the last step. A change of sign in the last bit before `t_b` is
    // CVODES' to report, unless `with_end`, or it was over well before `t_b`.
    Found screen(double t_a, double t_b, double root_tol, bool with_end);

    // The roots CVODES stopped at, those that leave the branch held or fire an event.
    std::vector<RootHit> cvodes_roots();

    // The time of CVODES' root at `t_root`, on the step screened from `t_from`: earlier
    // than that where a function that reads the time alone crosses there.
    double exact_time(double t_from, double t_root, double root_tol);

    // Adds to `hits`, CVODES' at `t_root`, the others within the root tolerance of it (G7):
    // what the screen found there, and what crosses just after it on the step, which ends
    // at `t_b`.
    void add_coincident(std::vector<RootHit> &hits, const Found &screened, double t_root,
                        double t_b, double root_tol);

    // The state at `t` on the last step; null where CVODES' interpolant does not reach. It
    // is good until the next call of any of these.
    const double *state_at(double t);

  private:
    struct Candidate {
        double t;
        RootHit hit;
    };

    void eval(double t, const double *x, std::vector<double> &out);
    bool eval_at(double t);
    double g_at(int p, int j) const {
        return g_pts_[static_cast<std::size_t>(p) * static_cast<std::size_t>(m_) +
                      static_cast<std::size_t>(j)];
    }
    double t_at(int p) const { return t_pts_[static_cast<std::size_t>(p)]; }

    void sample();
    bool take_polynomials();
    // Function `j` at `t` on the step.
    double value_at(int j, double t);
    void eval_on_polynomials(double t);
    void screen_slot(int j, bool with_end);
    void parked_exit(int j);
    void from_the_wrong_side(int j, bool with_end);
    bool flat_at_the_end(int j);
    bool sign_change(int j, double side, bool with_end, int &lowest);
    void go_down_a_dip(int j, double side, int lowest);
    // A golden-section descent to where function `j` comes closest to zero from `side`.
    struct Dip {
        double from = 0.0; // the function is still on `side` here, before `t`
        double t = 0.0;    // where the descent ended
        double g = 0.0;    // how far above zero it is there
        bool crosses() const { return g <= 0.0; }
    };
    Dip descend(int j, double side, double a, double b);
    void screen_on_the_clock(int j, bool with_end);
    // Where function `j` is first seen off `side` in (t_a_, `end`); `g_end` is what it reads there.
    std::optional<Dip> look_on_the_clock(int j, double side, double end, double g_end);
    void near_miss(int j, double t_min, double g_min);
    void add(int j, double t, int direction, bool parked_exit = false);
    double width_of_root(int j) const;
    double bisect_sign(int j, double lo, double hi, double g_lo);
    double bisect_parked_exit(int j, double lo, double hi);

    Impl &impl_;
    const HeldSolver solver_;
    HeldRootRuntime &roots_;
    const SensitivityState *sens_;
    int n_;
    int m_;
    // The time near_miss() last evaluated the model at, with the state there still in dky_.
    double evaluated_at_ = std::numeric_limits<double>::quiet_NaN();
    NVectorGuard dky_;
    // CVODES' polynomials on the last step, of the species the functions read alone: their
    // coefficients about the step's end t_end_, a species' together and the highest power
    // first. sample() reads every one of them at kHeldScreenPoints points, and CVodeGetDky
    // works out every species of the model at each.
    std::vector<NVectorGuard> derivatives_;
    std::vector<double> coefficients_;
    std::vector<double> x_read_;
    int order_ = 0;
    sunrealtype t_end_ = 0.0;
    std::vector<double> g_start_;
    std::vector<double> g_end_;
    std::vector<double> g_tmp_;
    std::vector<int> rootsfound_;
    // The stretch being screened, its points (both ends are among them) and the functions
    // there, one row a point.
    double t_a_ = 0.0;
    double t_b_ = 0.0;
    std::vector<double> on_the_clock_; // look_on_the_clock()'s function, point by point
    bool on_polynomials_ = false;      // whether take_polynomials() read the step
    double root_tol_ = 0.0;
    int last_ = 0;
    std::vector<double> t_pts_;
    std::vector<double> g_pts_;
    std::vector<Candidate> found_;
};

} // namespace bngsim
