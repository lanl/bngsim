// What a held run sees of its roots on CVODES' last step (contract D14, G3, G7): the
// values of the root functions, read on the step's own interpolant, and the crossings
// among them that CVODES' root finder does not report.

#pragma once

#include "cvode_impl.hpp"
#include "held_clock.hpp"
#include "held_roots.hpp"
#include "integrator.hpp"

#include <limits>
#include <vector>

namespace bngsim {

// The CVODES instance a held run steps, and the settings it was built with. A plain run's
// is the warm cache's, a sensitivity run's its own.
struct HeldSolver {
    CvodeMemGuard &mem;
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

    held::Tolerances tolerances() const { return {rtol, atol, atol_v, data.atol_tracking}; }
};

// The roots of a run, watched step by step. CVODES finds a root whose function has changed
// sign between the two ends of a step. This finds what it does not: a pair of crossings
// inside one step, by reading every function at kHeldScreenPoints points of the step and
// going down each dip between them; a function that starts the step at zero and leaves it
// for the side its branch does not hold; and, in a run with sensitivity columns, a surface
// that jumps and that the run touches to within the tolerance without crossing, where the
// columns have no answer.
//
// Its times are CVODES' (SolverClock), and the model is read at the run's time there.
class CvodeSimulator::Impl::HeldStepScreen {
  public:
    // `sens`: the run's columns, null in a plain run. The run goes from `t0` to `t_end`.
    HeldStepScreen(Impl &impl, const HeldSolver &solver, HeldRootRuntime &roots,
                   const SensitivityState *sens, double t0, double t_end);

    // The earliest crossing found, with every other one within the root tolerance of it.
    struct Found {
        double t = std::numeric_limits<double>::infinity();
        std::vector<RootHit> hits;
        bool any() const { return !hits.empty(); }
    };

    // The functions' values at the start of the stretch to be screened, and at its end. A stretch
    // starts anew where the run has restarted or a root has been handled.
    void start_at(double t, const double *x) {
        clock_.inputs_may_have_changed();
        eval(t, x, g_start_);
    }
    void end_at(double t, const double *x);
    // The functions at (t, x), on the branches held now.
    void read_at(double t, const double *x, std::vector<double> &out) {
        out.resize(static_cast<std::size_t>(m_));
        eval(t, x, out);
    }
    // How many points the stretches of a step are read at: kHeldScreenPoints, or more where one
    // root may be crossed some `crossings` times on it.
    void expect(double crossings);
    // Whether the stretch carried a switch surface further across, to the side the branch
    // held does not have.
    bool went_further_across() {
        return roots_.goes_on_across(g_start_, g_end_, [this](int j) { return stood_on(j); });
    }
    // The end of the stretch screened becomes the start of the next. A trigger whose threshold the
    // state is off there is read off the state from then on.
    void move_on();

    // The crossings between `t_a`, where start_at() read the functions, and `t_b`, where
    // end_at() did, both on the last step. A change of sign in the last bit before `t_b` is
    // CVODES' to report, unless `with_end`, or it was over well before `t_b`.
    Found screen(double t_a, double t_b, double root_tol, bool with_end);

    // The roots CVODES stopped at, those that leave the branch held or fire an event, on a step
    // whose end is at `t_end`, with the state `x_end`.
    std::vector<RootHit> cvodes_roots(double t_end, const double *x_end);

    // The time of CVODES' root at `t_root`, on the step screened from `t_from`: earlier
    // than that where a function that reads the time alone crosses there.
    double exact_time(double t_from, double t_root, double root_tol);

    // Adds to `hits`, CVODES' at `t_root`, the others within the root tolerance of it (G7):
    // what the screen found there, and what crosses just after it on the step, which ends
    // at `t_b`.
    void add_coincident(std::vector<RootHit> &hits, const Found &screened, double t_root,
                        double t_b, double root_tol);

    // Marks those of `hits`, at `t` on the last step, whose residual changes sign with no zero
    // (RootHit::leaps). The step was screened from `t_from`.
    void mark_leaps(std::vector<RootHit> &hits, double t_from, double t, double root_tol);

    // The state at `t` on the last step; null where CVODES' interpolant does not reach. It
    // is good until the next call of any of these.
    const double *state_at(double t);

  private:
    struct Candidate {
        double t;
        RootHit hit;
    };

    double run_time(double t) const { return solver_.data.clock.time(t); }
    void eval(double t, const double *x, std::vector<double> &out) {
        eval_there(run_time(t), x, out);
    }
    // The functions at `there`, a time of the run.
    void eval_there(double there, const double *x, std::vector<double> &out);
    bool eval_at(double t);
    double g_at(int p, int j) const {
        return g_pts_[static_cast<std::size_t>(p) * static_cast<std::size_t>(m_) +
                      static_cast<std::size_t>(j)];
    }
    double t_at(int p) const { return t_pts_[static_cast<std::size_t>(p)]; }

    void sample();
    bool take_polynomials();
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
    void near_miss(int j, double t_min, double g_min);
    void add(int j, double t, int direction, bool parked_exit = false);
    // Whether the state has been on function `j`'s surface to rounding for the whole stretch, so
    // that a change of its sign is no crossing: a state at rest there goes from the last double
    // before the surface to the first past it and back for as long as the run lasts.
    bool stood_on(int j);
    // Whether `g` is within the rounding of function `j` from `t_a` to `t_b` on the last step.
    bool on_it_from(double t_a, double t_b, int j, double g);
    // Whether function `j` changes sign at `t` without coming down to zero before it.
    bool leaps(int j, int direction, double t_from, double t, double root_tol);
    // Whether it does so the way its slope along the flow says.
    bool goes_with_its_slope(int j, int direction, double t);
    // The same, read off the surface at `t`, where the way to it is all rounding.
    bool leaps_beside(int j, double t);
    // Whether function `j` is off zero at `t`, and by not much more than its rounding.
    bool near_rounding(int j, double t);
    // How far from zero function `j` is there at the most, at `t` on the last step (0: any
    // distance tells).
    double rounding_of(int j, double t);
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
    HeldClock clock_;
    std::vector<double> g_start_;
    std::vector<double> g_end_;
    std::vector<double> g_tmp_;
    std::vector<int> rootsfound_;
    // The stretch being screened, its points (both ends are among them) and the functions
    // there, one row a point.
    double t_a_ = 0.0;
    double t_b_ = 0.0;
    bool on_polynomials_ = false; // whether take_polynomials() read the step
    double root_tol_ = 0.0;
    int points_ = held::kHeldScreenPoints;
    int last_ = 0;
    std::vector<double> t_pts_;
    std::vector<double> g_pts_;
    std::vector<Candidate> found_;
};

} // namespace bngsim
