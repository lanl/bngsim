// The surfaces a plain held run slides along (contract G8, issue #2057): where the flows on the two
// sides of a switch's surface both point into it, the state stays on the surface, and moves on the
// blend of the two flows that keeps it there.

#pragma once

#include "bngsim/held.hpp"
#include "cvode_impl.hpp"
#include "held_engine.hpp"
#include "held_normal.hpp"
#include "held_roots.hpp"
#include "held_screen.hpp"
#include "held_slid_triggers.hpp"

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace bngsim {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// The slides a run is on, and what CVODES asks of them.
//
// On K surfaces at once the flow is read at K + 1 corners: with every slide's switches on the lower
// side of its surface (f0), and with one slide's at a time on the upper side (f_j). With
// u_j = f_j - f0, the flow is f0 + sum(weight_j * u_j), the weights those with which no residual
// moves off its surface: A * weight = c, A_ij = -g_i'·u_j, c_i = g_i'·f0 + dg_i/dt. On one surface
// that is Filippov's rule, weight = a / (a - b), for the speeds a and b on the two sides. A slide
// lasts while its weight is between 0 and 1.
//
// More than one weight is an answer only where no rate reads two slides' switches together: the
// weights say how much of the time each holds, and not how much of it both do (a joint branch).
//
// Between two calls the model's slots hold what the conditions as written give on the surface
// (D13): what an event's trigger reads there.
class HeldSlides final : public held::Slides {
  public:
    HeldSlides(NetworkModel &model, const HeldSolver &solver, const HeldRootRuntime &roots,
               const std::vector<double> &branches);
    // Gives CVODES back what set_up_solver() took.
    ~HeldSlides() override;
    HeldSlides(const HeldSlides &) = delete;
    HeldSlides &operator=(const HeldSlides &) = delete;

    // ── What the classification asks (held::Slides) ─────────────────────────

    bool any() const override { return !slides_.empty(); }
    bool on(int surface) const override { return find(surface) != nullptr; }
    double boundary(int surface) const override;
    bool begin(double t, const double *x, int surface, double boundary,
               std::vector<HeldFlip> &as_written) override;
    void end(int surface) override;
    bool within_tolerance(double t, const double *x, int surface) override;
    int lead(int surface) const override;
    int side_left_for(double t, const double *x, int surface) override;
    bool holds(double t, const double *x) override;
    void leaves(int surface, int side) override;
    bool put_on_sides(double t, double *x) override;
    void comes_to(double t, const double *x, int surface) override;

    // Goes on, from (t, x), with the slides of the run that left `carry`, for the start to classify
    // as it does those of an instant. False where there are none.
    bool go_on(double t, const double *x, const NetworkModel::EventCarry &carry,
               std::vector<HeldFlip> &as_written);
    void leave_to_the_next(NetworkModel::EventCarry &carry) const;

    // The events' triggers while the run slides.
    SlidTriggers &triggers() { return triggers_; }
    const SlidTriggers &triggers() const { return triggers_; }

    // ── The flows ───────────────────────────────────────────────────────────

    // The blend of the flows `read` gives on the branches set, their scales and their terms.
    using ReadFlows = std::function<void(double *f, double *scale, std::size_t *terms)>;
    void flows_with_scale(double t, const double *x, const ReadFlows &read, double *f,
                          double *scale, std::size_t *terms);
    // The blend of the interpreted flows.
    void flows(double t, const double *x, double *f);
    // The blend of the `n` outputs `read` gives on the branches set. Null where it gives none.
    const double *outputs(double t, const double *x, std::size_t n,
                          const std::function<const double *()> &read);

    // ── What CVODES asks ────────────────────────────────────────────────────

    // Gives CVODES the Jacobian, the linear solver and the projection of the slides the run is on,
    // or takes them back. Before each restart.
    void set_up_solver();
    // Refuses the run where a rate at (t, x) reads the joint branch of two slides.
    void refuse_a_joint_rate(double t, const double *x);
    // The right-hand side: `body`'s, blended.
    int rhs(double t, N_Vector y, N_Vector ydot, RhsBody body);
    // Overwrites the root functions of the surfaces slid along in `gout`: a slide's first surface
    // gets the function that crosses zero where the slide ends, the others none.
    void root_functions(double t, const double *x, double *gout);
    // Whether root function `j` is the end of a slide, or one that a slide has put out of use.
    bool ends_a_slide(int j) const;
    bool out_of_use(int j) const;

  private:
    // A surface slid along. Several are one where they are the same surface (`X > 1`, `2*X < 2`):
    // `way` is -1 where the residual falls as the first's rises.
    struct Member {
        int surface = -1;
        double boundary = 0.0;
        int way = 1;
        std::vector<double> below; // its slots, by the side of the first's residual
        std::vector<double> on;
        std::vector<double> above;
    };
    using Slide = std::vector<Member>;
    // One that has ended, and the side of its first surface the state leaves it for, 0 where none.
    struct Ended {
        Slide slide;
        int side = 0;
    };

    const HeldRoot &root(int surface) const {
        return roots_.plan->roots[static_cast<std::size_t>(surface)];
    }
    const Slide *find(int surface) const;
    Member member(double t, const double *x, int surface, double boundary, int way) const;
    void read_normal(double t, const double *x, int surface, double boundary,
                     HeldNormal &out) const {
        held_read_normal(model_, roots_, t, x, surface, boundary, out);
    }
    bool reads_a_slot_of(const Slide &slide) const;
    std::vector<char> those_moving(double t, const double *x);
    bool put_on_side(double t, double *x, const Ended &ended, const std::vector<double> &way);
    // How far the state is on `side` of the surfaces `slide` was along, by the least of them.
    double least_on_side(double t, const double *x, const Slide &slide, int side);
    // The flows above `slide` less those below it, on the branches set besides.
    std::vector<double> jump_across(double t, const double *x, const Slide &slide);

    // The corners.
    void find_corners(double t, const double *x);
    static std::vector<std::vector<std::size_t>> joint_sets(std::size_t k);
    // Where in `value`, one entry a corner, a rate or an output reads a joint branch: the slides.
    // Empty where it reads none. `size` is what its rounding is measured against.
    const std::vector<std::size_t> *joint_in(const std::vector<double> &value, double size) const;
    [[noreturn]] void refuse_joint(double t, const std::string &what,
                                   const std::vector<std::size_t> &slides) const;
    void set_slots(const std::vector<double> &values);
    // Calls `read(c)` with the slots at corner `c`, for each until one returns other than 0; with
    // `joint`, at the corners of joint_ after the others. The slots are then put back.
    template <class Read> int each_corner(double t, const double *x, Read read, bool joint = false);
    int read_flows(double t, N_Vector y, RhsBody body);
    void read_flows(double t, const double *x);
    bool weigh(double t, const double *x);
    void blend(N_Vector out) const;
    double weight_of_corner(std::size_t c) const;
    N_Vector view(const double *x);
    RhsBody body() const { return rhs_body_of(solver_.data); }

    // CVODES' callbacks, and what they are made of.
    static int jacobian_fn(sunrealtype t, N_Vector y, N_Vector fy, SUNMatrix J, void *user_data,
                           N_Vector tmp1, N_Vector tmp2, N_Vector tmp3);
    static int project_fn(sunrealtype t, N_Vector y, N_Vector corr, sunrealtype eps, N_Vector err,
                          void *user_data);
    // `u` is on the solver's clock.
    int jacobian(double u, N_Vector y, SUNMatrix J, N_Vector tmp1, N_Vector tmp2, N_Vector tmp3);
    void read_weight_gradients(double t, N_Vector y, SUNMatrix J);
    int project(double t, N_Vector y, N_Vector corr);
    static int setup_fn(SUNLinearSolver ls, SUNMatrix A);
    static int solve_fn(SUNLinearSolver ls, SUNMatrix A, N_Vector x, N_Vector b, sunrealtype tol);
    int setup(SUNMatrix A);
    int solve(SUNMatrix A, N_Vector x, N_Vector b, sunrealtype tol);
    void grow(std::vector<NVectorGuard> &vectors, std::size_t n);
    void release_solver() noexcept;

    NetworkModel &model_;
    const HeldSolver solver_;
    const HeldRootRuntime &roots_;
    const std::vector<double> &branches_;
    const std::size_t n_;
    std::vector<Slide> slides_;
    std::vector<Ended> ended_; // since put_on_sides()
    SlidTriggers triggers_;

    // The slots that differ between the corners, their values at each, and as the run holds them;
    // good while `branches_` is `corners_of_`.
    std::vector<int> slots_;
    std::vector<std::vector<double>> corners_;
    std::vector<std::vector<std::size_t>> joint_; // the slides above at each corner past the K + 1
    std::vector<double> held_;
    std::vector<double> corners_of_;

    // As last read by weigh(): the residuals, the flows at the corners, and the weights.
    std::vector<HeldNormal> normals_;
    std::vector<NVectorGuard> f_;
    std::vector<double> A_;
    std::vector<double> weights_;
    NVectorGuard view_;
    std::vector<double> outputs_;

    // The Jacobian is B + sum(u_j * grad(weight_j)'), B the blend of the corners', which the matrix
    // holds. The rest is in jump_ and weight_gx_, and the solver solves with it (Woodbury).
    std::vector<NVectorGuard> jump_;
    std::vector<std::vector<double>> weight_gx_;
    std::vector<NVectorGuard> solved_jump_;
    std::vector<double> small_; // I - gamma * weight_gx' * solved_jump
    double gamma_ = 0.0;
    std::vector<double> matrix_;

    // The linear solver's own functions, and those it has while the run slides. SUNDIALS calls the
    // first, whose address is that of the whole.
    struct SolverOps {
        _generic_SUNLinearSolver_Ops ops;
        HeldSlides *slides;
    };
    SUNLinearSolver_Ops own_ops_ = nullptr;
    SolverOps ops_{};
    bool set_up_ = false;
    bool projects_ = false;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim
