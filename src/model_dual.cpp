// bngsim/src/model_dual.cpp — the right-hand side and the functions on dual
// numbers, for derivatives that are exact where there is no closed form
// (issue #1330)
//
// A difference quotient of the right-hand side steps each species by 1.5e-8 of
// the larger of itself and the state's largest concentration, and reads a
// secant. Beside a species at 1e8 that step is 1.5 in a species at 0, and a law
// can be written whose secants agree at every pair of steps a check takes: a
// Hill law at 0 with K = h/√2 gave dG*/ds = 2.13 for 0, a kink just past the
// state 4.76 for 0, with jacobian="fd" or one law the closed form declines.
// Dual numbers give the derivative itself, of each law as the interpreter
// evaluates it, branch by branch (bngsim/dual.hpp).
//
// The evaluation mirrors NetworkModel::compute_derivs_core (model.cpp) step for
// step: observables, the functions in their strongly connected order, each
// reaction's rate as compute_rxn_rate forms it on the ODE path, and the net
// stoichiometry. Each value is formed as model.cpp forms it, statement for
// statement, so that a compiler that fuses a multiply into an add does so on
// both; the derivative is carried beside it. Every fill then checks the values
// against compute_derivs() at the same state (dual_matches_rhs_), so a part of
// the model this mirror does not follow is refused, not differentiated wrong.
//
// There are two lanes (issue #2279, "Two speeds" in bngsim/dual.hpp). Every
// evaluation runs on Duals, a value and a derivative each. One along a
// direction that met a point where a leading term begins (a pole or a fold at
// a species at 0) is run again on LeadDuals, which hold leading terms, and
// that one's answers are kept: one parameter's derivatives, or a column of a
// Jacobian. A column evaluates, on either lane, only the functions that move
// along it, and the reactions on Duals from them (dual_evaluate_column_). So
// an evaluation that begins none costs no more than it did before there were
// leading terms, and the lane of LeadDuals is not built for a model that never
// begins one.

#include "bngsim/dual.hpp"
#include "bngsim/expression.hpp"
#include "bngsim/mm_jacobian.hpp"
#include "bngsim/model.hpp"
#include "model_impl.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace bngsim {

namespace {

// One lane of the dual evaluation, on duals of type D (a Dual or a LeadDual):
// an evaluator of the model's expressions on D, what they read, and the last
// evaluation's answers.
template <class D> struct DualLane {
    std::unique_ptr<BasicExprTkDualEvaluator<D>> eval;
    std::vector<D> params;      // parallel to Impl::parameters
    std::vector<D> observables; // parallel to Impl::observables
    std::vector<D> species;     // the species names expressions may read
    D time;
    std::vector<int> param_ids;    // dual expression of a derived parameter, or -1
    std::vector<int> function_ids; // dual expression of a function, or -1
    // Dual expressions of the evaluator's others, by its id: compiled when
    // asked for, -1 where one does not compile (dual_expression_derivative).
    std::unordered_map<int, int> expression_ids;

    // The last evaluation: f's values and derivatives, each species' terms
    // summed in absolute value (the scale a value is rounded on), and each
    // function's dual (NaN where it was not evaluated).
    std::vector<double> f, df, gross;
    std::vector<D> funcs;
};

} // namespace

// The lane of Duals, which every evaluation runs on, is the shadow itself.
struct NetworkModel::DualShadow : DualLane<Dual> {
    // What the model's expressions were when this was built: the evaluator id
    // of each parameter and function, and each table's address. Built again
    // where any of them moves (set_param detaching an expression,
    // set_function_eval_expression, a table added after load).
    std::vector<std::intptr_t> key;
    std::string unsupported;

    // The lane of LeadDuals (issue #2279), built from the same texts the first
    // time an evaluation on Duals notes that a leading term begins; `lead_tried`
    // once that was attempted, so that a lane that does not build is not built
    // at every fill. `lead_evaluations` counts the evaluations run on it.
    std::unique_ptr<DualLane<LeadDual>> lead;
    bool lead_tried = false;
    long long lead_evaluations = 0;
    // The state's direction, for dual_expression_derivative: zero between calls.
    std::vector<double> direction;
    // For tests: BNGSIM_DUAL_LEADING_TERMS=always, read when this is built,
    // runs every evaluation along a direction on LeadDuals, with none on Duals
    // first. Its answers are the two lanes' to the bit, which is what the two
    // speeds rest on (python/tests/test_dual_jacobian_leading_term.py).
    bool always_lead = false;

    // The functions that move along each species' column: their positions in
    // var_param_bindings, in that order, from function_species_reads (the
    // reads the Jacobian's pattern rests on), found once (`moving_tried`). A
    // column evaluates these functions alone, on Duals and, where a leading
    // term begins, again on LeadDuals (dual_evaluate_column_); every other
    // function holds there what it holds at the fill's state with no
    // direction: `dual_base` and `lead_base`, the function-bound parameters of
    // each lane there by position, and `base_funcs`, the functions on Duals.
    // `moving_known` is false where the reads may not be the functions' (a
    // body replaced by set_function_eval_expression), and a column evaluates
    // every function.
    std::vector<std::vector<int>> moving;
    bool moving_tried = false;
    bool moving_known = false;
    std::vector<Dual> dual_base;
    std::vector<Dual> base_funcs;
    std::vector<LeadDual> lead_base;

    // Scratch for compute_derivs at the same state.
    std::vector<double> rhs;
};

namespace {

std::vector<std::intptr_t> dual_shadow_key(const NetworkModel::Impl &impl) {
    std::vector<std::intptr_t> key;
    key.reserve(impl.parameters.size() + impl.functions.size() + impl.table_functions.size() + 3);
    key.push_back(impl.uses_rateof ? 1 : 0);
    key.push_back(static_cast<std::intptr_t>(impl.parameters.size()));
    for (const auto &p : impl.parameters) {
        key.push_back(p.evaluator_id);
    }
    key.push_back(static_cast<std::intptr_t>(impl.functions.size()));
    for (const auto &fn : impl.functions) {
        key.push_back(fn.evaluator_id);
    }
    for (const auto &tf : impl.table_functions) {
        key.push_back(reinterpret_cast<std::intptr_t>(tf.get()));
    }
    return key;
}

// A table's value and slope at its index, as a dual (TableFunction): the
// interval evaluate_at reads, and at a knot the index moves across, the tie.
template <class D> D dual_table(const TableFunction &tf, const D &x) {
    const double value = tf.evaluate_at(x.v);
    // The piece: a step table's value, a linear table's slope (which changes
    // only at a corner).
    if (std::isfinite(x.v)) {
        dual_note_branch(tf.method() == InterpolationMethod::Step ? value : tf.slope_at(x.v));
    }
    if (x.d == 0.0 || !std::isfinite(x.v)) {
        return D(value, x.d == 0.0 ? 0.0 : std::numeric_limits<double>::quiet_NaN());
    }
    if (!tf.is_knot(x.v)) {
        return D(value, tf.slope_at(x.v) * x.d);
    }
    // On a knot: the slope of the interval to its right is the one the value
    // reads; a step table jumps there.
    const bool corner =
        tf.method() == InterpolationMethod::Step || tf.slope_at(x.v) != tf.left_slope_at(x.v);
    if (!corner) {
        return D(value, tf.slope_at(x.v) * x.d);
    }
    DualContext &ctx = dual_context();
    ctx.tied = true;
    // A linear table is continuous at its knots: a side's value is the knot's,
    // not the one a rounding past it reads (slope·ulp, which beside a species
    // whose terms are nothing would read as a jump).
    const auto side = [&](bool up) {
        const double past = std::nextafter(x.v, up ? std::numeric_limits<double>::infinity()
                                                   : -std::numeric_limits<double>::infinity());
        const double side_value =
            tf.method() == InterpolationMethod::Step ? tf.evaluate_at(past) : value;
        return D(side_value, (up ? tf.slope_at(x.v) : tf.left_slope_at(x.v)) * x.d);
    };
    switch (ctx.tie) {
    case DualTie::Above:
        return side(x.d > 0.0);
    case DualTie::Below:
        return side(x.d < 0.0);
    case DualTie::Value:
    default:
        return D(value, tf.slope_at(x.v) * x.d);
    }
}

// Build `s`: an evaluator on D of every expression the model compiled, read
// from slots of `s`. Empty, or why the model has none.
template <class D> std::string dual_build_lane(NetworkModel::Impl &impl, DualLane<D> &s) {
    const std::size_t np = impl.parameters.size();
    const std::size_t no = impl.observables.size();
    const std::size_t ns = impl.species.size();
    s.params.assign(np, D());
    s.observables.assign(no, D());
    s.species.assign(ns, D());
    s.param_ids.assign(np, -1);
    s.function_ids.assign(impl.functions.size(), -1);
    s.funcs.assign(impl.functions.size(), D());
    s.f.assign(ns, 0.0);
    s.df.assign(ns, 0.0);
    s.gross.assign(ns, 0.0);

    // NetworkModel::clone()'s order of registration, name for name, so that
    // each key is the one the interpreter's evaluator gave the same name.
    s.eval = std::make_unique<BasicExprTkDualEvaluator<D>>();
    s.eval->set_time_ptr(&s.time);
    for (std::size_t i = 0; i < np; ++i) {
        s.eval->try_define_variable(impl.parameters[i].name, &s.params[i]);
    }
    for (std::size_t j = 0; j < no; ++j) {
        s.eval->try_define_variable(impl.observables[j].name, &s.observables[j]);
    }
    for (std::size_t i = 0; i < ns; ++i) {
        s.eval->try_define_variable(impl.species[i].name, &s.species[i]);
    }
    try {
        for (std::size_t i = 0; i < np; ++i) {
            const auto &p = impl.parameters[i];
            if (!p.expression.empty() && p.evaluator_id >= 0) {
                s.param_ids[i] =
                    s.eval->compile_preprocessed(impl.evaluator->preprocessed_expr(p.evaluator_id));
            }
        }
        // A table reads its index through a pointer into the model: the clock,
        // a parameter or an observable. Its dual reads the same slot here.
        for (const auto &tf_ptr : impl.table_functions) {
            const TableFunction *tf = tf_ptr.get();
            const double *index = tf->index_ptr();
            const D *slot = nullptr;
            if (index == &impl.current_time) {
                slot = &s.time;
            }
            for (std::size_t i = 0; slot == nullptr && i < np; ++i) {
                if (index == &impl.parameters[i].value) {
                    slot = &s.params[i];
                }
            }
            for (std::size_t j = 0; slot == nullptr && j < no; ++j) {
                if (index == &impl.observables[j].total) {
                    slot = &s.observables[j];
                }
            }
            if (slot == nullptr) {
                return std::string("table function '" + tf->name() +
                                   "' reads an index the dual evaluation does not hold");
            }
            if (!s.eval->define_function("tfun_" + tf->name(),
                                         [tf, slot]() { return dual_table(*tf, *slot); })) {
                return std::string("table function '" + tf->name() + "' could not be registered");
            }
        }
        for (std::size_t k = 0; k < impl.functions.size(); ++k) {
            const auto &fn = impl.functions[k];
            if (fn.evaluator_id >= 0) {
                s.function_ids[k] = s.eval->compile_preprocessed(
                    impl.evaluator->preprocessed_expr(fn.evaluator_id));
            }
        }
    } catch (const std::exception &e) {
        return std::string("an expression of it does not compile on dual numbers: ") + e.what();
    }
    return std::string();
}

// The observables on a lane at (conc, dconc), dconc null where nothing moves:
// update_observables, statement for statement, over the state as a rate law
// reads it, the amount for an amount-valued species
// (compute_species_factor_ode).
template <class Lane>
void dual_sum_observables(const NetworkModel::Impl &impl, Lane &s, const double *conc,
                          const double *dconc, const std::vector<int> *only = nullptr) {
    using D = std::decay_t<decltype(s.time)>;
    const int ns = static_cast<int>(impl.species.size());
    const std::size_t count = only != nullptr ? only->size() : impl.observables.size();
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t j = only != nullptr ? static_cast<std::size_t>((*only)[k]) : k;
        double total = 0.0;
        double total_d = 0.0;
        for (const auto &entry : impl.observables[j].entries) {
            const int idx0 = entry.species_index - 1;
            if (idx0 >= 0 && idx0 < ns) {
                const auto &sp = impl.species[static_cast<std::size_t>(idx0)];
                double v = conc[idx0];
                double d = dconc != nullptr ? dconc[idx0] : 0.0;
                if (sp.amount_valued) {
                    v *= sp.volume_factor;
                    d *= sp.volume_factor;
                }
                total += entry.factor * v;
                total_d += entry.factor * d;
            }
        }
        s.observables[j] = D::input(total, total_d);
    }
}

} // namespace

NetworkModel::DualShadow *NetworkModel::dual_shadow_() {
    // The difference quotients these replace still run for a model with no
    // dual evaluation; this switch puts any model on them, so that their
    // checks stay tested (python/tests/test_differenced_jacobian_agreement.py).
    if (std::getenv("BNGSIM_NO_DUAL_NUMBERS") != nullptr) {
        thread_local DualShadow off;
        off.unsupported = "BNGSIM_NO_DUAL_NUMBERS is set";
        return &off;
    }
    std::vector<std::intptr_t> key = dual_shadow_key(*impl_);
    if (impl_->dual_shadow && impl_->dual_shadow->key == key) {
        return impl_->dual_shadow.get();
    }
    auto shadow = std::make_shared<DualShadow>();
    shadow->key = std::move(key);
    auto &s = *shadow;
    auto &impl = *impl_;
    const char *leading_terms = std::getenv("BNGSIM_DUAL_LEADING_TERMS");
    s.always_lead = leading_terms != nullptr && std::strcmp(leading_terms, "always") == 0;

    const auto refuse = [&](std::string why) {
        s.unsupported = std::move(why);
        s.eval.reset();
        impl_->dual_shadow = shadow;
        return impl_->dual_shadow.get();
    };

    if (impl.uses_rateof) {
        return refuse("it reads rateOf(), whose derivative is the derivative of the right-hand "
                      "side itself");
    }
    const auto &starts = impl.shared->function_scc_starts;
    for (std::size_t g = 0; g + 1 < starts.size(); ++g) {
        if (starts[g + 1] - starts[g] != 1) {
            return refuse("a group of its functions read each other, which no order of "
                          "evaluation resolves");
        }
    }
    std::string why = dual_build_lane(impl, static_cast<DualLane<Dual> &>(s));
    if (!why.empty()) {
        return refuse(std::move(why));
    }
    impl_->dual_shadow = shadow;
    return impl_->dual_shadow.get();
}

std::string NetworkModel::dual_unsupported_reason() { return dual_shadow_()->unsupported; }

// The lane of LeadDuals of `s`, built the first time it is wanted. False where
// it does not build.
bool NetworkModel::dual_lead_lane_(DualShadow &s) {
    if (!s.lead_tried) {
        s.lead_tried = true;
        auto lane = std::make_unique<DualLane<LeadDual>>();
        if (dual_build_lane(*impl_, *lane).empty()) {
            s.lead = std::move(lane);
        }
    }
    return s.lead != nullptr;
}

// The functions each species' column moves (DualShadow::moving), found the
// first time they are wanted. False where they are not known.
bool NetworkModel::dual_moving_(DualShadow &s) {
    if (!s.moving_tried) {
        s.moving_tried = true;
        const Impl &impl = *impl_;
        const auto &reads = impl.shared->function_species_reads;
        const auto &bindings = impl.shared->var_param_bindings;
        const std::size_t ns = impl.species.size();
        s.moving_known = reads.size() == impl.functions.size();
        for (const auto &fn : impl.functions) {
            s.moving_known = s.moving_known && fn.eval_expression.empty();
        }
        s.moving.assign(s.moving_known ? ns : 0, {});
        for (std::size_t p = 0; s.moving_known && p < bindings.size(); ++p) {
            for (const int j : reads[static_cast<std::size_t>(bindings[p].first)]) {
                if (j >= 0 && static_cast<std::size_t>(j) < ns) {
                    s.moving[static_cast<std::size_t>(j)].push_back(static_cast<int>(p));
                }
            }
        }
    }
    return s.moving_known;
}

// One evaluation on duals at (t, conc), the species moving along `dconc` (null:
// none do) and the parameter `seed_param` along itself (-1: none). Fills
// shadow.f / df / gross and shadow.funcs; with `functions_only`, the functions
// alone. False where the model has no dual evaluation. `s` is the lane it runs
// on, and D that lane's dual.
template <class Lane>
bool NetworkModel::dual_evaluate_(Lane &s, double t, const double *conc, const double *dconc,
                                  int seed_param, bool functions_only, bool with_deferred,
                                  double dt, bool names_move, const ReadPlan *reads) {
    if (!s.eval) {
        return false;
    }
    using D = std::decay_t<decltype(s.time)>;
    auto &impl = *impl_;
    const int ns = n_species();
    const int np = static_cast<int>(impl.parameters.size());

    const bool all = reads == nullptr || reads->full;
    const auto set_param = [&](int i) {
        s.params[static_cast<std::size_t>(i)] = D::input(
            impl.parameters[static_cast<std::size_t>(i)].value, i == seed_param ? 1.0 : 0.0);
    };
    // Where a parameter moves, any may move with it.
    if (all || seed_param >= 0) {
        for (int i = 0; i < np; ++i) {
            set_param(i);
        }
    } else {
        std::for_each(reads->parameters.begin(), reads->parameters.end(), set_param);
    }
    // A parameter derived from the one that moves moves with it, in the order
    // refresh_derived_params() takes, the moving one held against its own
    // expression as sync_params(held) holds it.
    if (seed_param >= 0) {
        for (const int pi : impl.shared->derived_param_order) {
            const auto &p = impl.parameters[static_cast<std::size_t>(pi)];
            const int id = s.param_ids[static_cast<std::size_t>(pi)];
            if (pi != seed_param && p.is_expression && p.evaluator_id >= 0 && id >= 0) {
                s.params[static_cast<std::size_t>(pi)] = s.eval->evaluate(id);
            }
        }
    }
    // A species name an expression reads is the Species slot the interpreter
    // binds, which compute_derivs does not move: a constant here as there. An
    // event reads it after the state is written into it (`names_move`).
    const auto set_species = [&](int i) {
        s.species[static_cast<std::size_t>(i)] =
            names_move ? D::input(conc[i], dconc != nullptr ? dconc[i] : 0.0)
                       : D(impl.species[static_cast<std::size_t>(i)].concentration);
    };
    if (all) {
        for (int i = 0; i < ns; ++i) {
            set_species(i);
        }
    } else {
        std::for_each(reads->species.begin(), reads->species.end(), set_species);
    }
    s.time = dt != 0.0 ? D::input(t, dt) : D(t);

    const bool evaluate_functions_here = impl.has_functions || functions_only;
    std::fill(s.funcs.begin(), s.funcs.end(), D(std::numeric_limits<double>::quiet_NaN()));
    if (evaluate_functions_here) {
        dual_sum_observables(impl, s, conc, dconc, all ? nullptr : &reads->observables);
        // evaluate_functions: one function a group, as dual_shadow_ checked.
        const auto &bindings = impl.shared->var_param_bindings;
        DualHypots *hypots = dual_context().hypots;
        for (const auto &[func_idx, param_idx] : bindings) {
            if (!all && std::find(reads->functions.begin(), reads->functions.end(), func_idx) ==
                            reads->functions.end()) {
                continue;
            }
            const auto &fn = impl.functions[static_cast<std::size_t>(func_idx)];
            const int id = s.function_ids[static_cast<std::size_t>(func_idx)];
            if (fn.evaluator_id < 0 || id < 0 || (fn.deferred && !with_deferred)) {
                continue;
            }
            if (hypots != nullptr) {
                hypots->function = func_idx;
            }
            const D val = s.eval->evaluate(id);
            s.params[static_cast<std::size_t>(param_idx)] = val;
            s.funcs[static_cast<std::size_t>(func_idx)] = val;
        }
        if (hypots != nullptr) {
            hypots->function = -1;
        }
    }
    if (functions_only) {
        return true;
    }
    return dual_reactions_(s, conc, dconc);
}

// The reactions' part of an evaluation (compute_rxn_rate on the ODE path, and
// the net stoichiometry), from the parameters `s` holds, the functions' among
// them: shadow.f / df / gross. It reads each parameter's value and derivative
// alone, so that its answers on the two lanes are one where the parameters'
// are.
template <class Lane>
bool NetworkModel::dual_reactions_(Lane &s, const double *conc, const double *dconc) {
    using D = std::decay_t<decltype(s.time)>;
    auto &impl = *impl_;
    const int ns = n_species();
    const int np = static_cast<int>(impl.parameters.size());
    const auto &species_list = impl.species;
    const auto read_species = [&](int si) {
        double v = conc[si];
        double d = dconc != nullptr ? dconc[si] : 0.0;
        if (species_list[static_cast<std::size_t>(si)].amount_valued) {
            v *= species_list[static_cast<std::size_t>(si)].volume_factor;
            d *= species_list[static_cast<std::size_t>(si)].volume_factor;
        }
        return D::input(v, d);
    };

    std::fill(s.f.begin(), s.f.end(), 0.0);
    std::fill(s.df.begin(), s.df.end(), 0.0);
    std::fill(s.gross.begin(), s.gross.end(), 0.0);
    const auto &params = s.params;
    const int nr = n_reactions();
    for (int r = 0; r < nr; ++r) {
        const auto &rxn = impl.shared->reactions[static_cast<std::size_t>(r)];
        // compute_rxn_rate, ODE path.
        double rate = 0.0;
        double rate_d = 0.0;
        switch (rxn.rate_law_type) {
        case RateLawType::Elementary:
        case RateLawType::Functional: {
            const int k_idx = rxn.rate_param_idx0;
            if (k_idx < 0 || k_idx >= np) {
                return false; // compute_derivs throws on it
            }
            const D k = params[static_cast<std::size_t>(k_idx)];
            rate = k.v * rxn.stat_factor;
            rate_d = k.d * rxn.stat_factor;
            if (rxn.apply_species_factor) {
                // The product, and its derivative by the product rule.
                double factor = 1.0;
                double factor_d = 0.0;
                for (const int ri : rxn.reactant_indices) {
                    const int si = ri - 1;
                    if (si >= 0 && si < ns) {
                        const D v = read_species(si);
                        factor_d = dual_product_derivative(factor, factor_d, v.v, v.d);
                        factor *= v.v;
                    }
                }
                // Issue #2242: where the species factor is 0, rate'·factor is 0,
                // the rule the closed form took in #2238 (issue #1825,
                // functional_jac_scatter.hpp). The function's derivative need
                // not be finite there: a Hill law is Vmax·S^(h−1)/(Kh^h + S^h)
                // times S, and at S = 0 its function's slope holds
                // (h−1)·S^(h−2), infinite for 1 < h < 2, so rate'·factor read
                // inf·0 = NaN where the law's slope is 0. The rate is the
                // function times a factor that is 0 at the state, so its
                // derivative along the direction is the function's limit from
                // that side times factor', and 0 where the factor does not
                // move (a parameter's direction: the function along h at h = 1
                // holds S^(h−1)·ln(S), and the rate is 0 at every h). The term
                // kept, rate·factor', takes the function's value for that
                // limit, so where the factor moves the rule needs the two to
                // be one. They are where rate' is infinite, a vertical tangent,
                // or finite. Where it is NaN the function may jump, and the
                // product rule's NaN stays: k·z^S with z = 0 is k at S = 0 and
                // 0 above it (pow, dual.hpp), so on S -> P the rate is 0 all
                // along S and its slope is 0, where the rule would read k (as
                // the compiled sensitivity right-hand side does, #2238). A
                // function that is not finite there is left to the product
                // rule too, as before.
                if (factor == 0.0 && std::isfinite(rate) &&
                    (factor_d == 0.0 || !std::isnan(rate_d))) {
                    rate_d = factor_d != 0.0 ? rate * factor_d : 0.0;
                } else {
                    rate_d = dual_product_derivative(rate, rate_d, factor, factor_d);
                }
                rate *= factor;
            }
            break;
        }
        case RateLawType::MichaelisMenten: {
            if (rxn.rate_law_param_indices.size() < 2) {
                return false;
            }
            const int kcat_idx = rxn.rate_law_param_indices[0] - 1;
            const int km_idx = rxn.rate_law_param_indices[1] - 1;
            if (kcat_idx < 0 || kcat_idx >= np || km_idx < 0 || km_idx >= np) {
                return false;
            }
            const D kcat = params[static_cast<std::size_t>(kcat_idx)];
            const D Km = params[static_cast<std::size_t>(km_idx)];
            if (rxn.reactant_indices.size() >= 2) {
                const int e_si = rxn.reactant_indices[0] - 1;
                const int s_si = rxn.reactant_indices[1] - 1;
                if (e_si >= 0 && e_si < ns && s_si >= 0 && s_si < ns) {
                    // compute_rxn_rate reads conc[] here, not the amount.
                    const D E(conc[e_si], dconc != nullptr ? dconc[e_si] : 0.0);
                    const D S(conc[s_si], dconc != nullptr ? dconc[s_si] : 0.0);
                    const MMTqssa q = mm_tqssa(Km.v, E.v, S.v);
                    rate = q.KpsF > 0.0 ? kcat.v * rxn.stat_factor * q.sFree * E.v / q.KpsF : 0.0;
                    rate += (kcat.v - kcat.v) + (Km.v - Km.v) + (E.v - E.v) + (S.v - S.v);
                    // The partials of mm_jacobian.hpp, and ∂/∂Km = −rate/D,
                    // ∂/∂kcat = rate/kcat: 0 where the rate is degenerate.
                    if (q.KpsF > 0.0 && q.D > 0.0) {
                        const double C = kcat.v * rxn.stat_factor;
                        if (E.d != 0.0) {
                            rate_d += C * q.sFree / q.D * E.d;
                        }
                        if (S.d != 0.0) {
                            rate_d += C * E.v * Km.v / (q.KpsF * q.D) * S.d;
                        }
                        if (Km.d != 0.0) {
                            rate_d += -rate / q.D * Km.d;
                        }
                        if (kcat.d != 0.0) {
                            rate_d += rxn.stat_factor * q.sFree * E.v / q.KpsF * kcat.d;
                        }
                    }
                }
            }
            break;
        }
        }

        if (rate == 0.0 && rate_d == 0.0) {
            continue;
        }

        if (rxn.per_species_volume_scaling) {
            const auto divisor = [&](int si) {
                const int lv = species_list[static_cast<std::size_t>(si)].ode_live_volume_idx0;
                if (lv >= 0 && lv < ns) {
                    const double v_live = conc[lv];
                    if (v_live > 0.0) {
                        return D(v_live, dconc != nullptr ? dconc[lv] : 0.0);
                    }
                }
                return D(species_list[static_cast<std::size_t>(si)].volume_factor);
            };
            for (const auto &[si, m] : rxn.net_loss) {
                if (si < ns) {
                    const D term = D(rate, rate_d) / divisor(si);
                    s.f[static_cast<std::size_t>(si)] -= m == 1.0 ? term.v : m * term.v;
                    s.df[static_cast<std::size_t>(si)] -= m == 1.0 ? term.d : m * term.d;
                    s.gross[static_cast<std::size_t>(si)] += std::abs(m * term.v);
                }
            }
            for (const auto &[si, m] : rxn.net_gain) {
                if (si < ns) {
                    const D term = D(rate, rate_d) / divisor(si);
                    s.f[static_cast<std::size_t>(si)] += m == 1.0 ? term.v : m * term.v;
                    s.df[static_cast<std::size_t>(si)] += m == 1.0 ? term.d : m * term.d;
                    s.gross[static_cast<std::size_t>(si)] += std::abs(m * term.v);
                }
            }
            continue;
        }
        for (const auto &[si, m] : rxn.net_loss) {
            if (si < ns) {
                if (m == 1.0) {
                    s.f[static_cast<std::size_t>(si)] -= rate;
                    s.df[static_cast<std::size_t>(si)] -= rate_d;
                } else {
                    s.f[static_cast<std::size_t>(si)] -= m * rate;
                    s.df[static_cast<std::size_t>(si)] -= m * rate_d;
                }
                s.gross[static_cast<std::size_t>(si)] += std::abs(m * rate);
            }
        }
        for (const auto &[si, m] : rxn.net_gain) {
            if (si < ns) {
                s.f[static_cast<std::size_t>(si)] += m == 1.0 ? rate : m * rate;
                s.df[static_cast<std::size_t>(si)] += m == 1.0 ? rate_d : m * rate_d;
                s.gross[static_cast<std::size_t>(si)] += std::abs(m * rate);
            }
        }
    }
    for (const auto &sp : species_list) {
        if (sp.fixed) {
            s.f[static_cast<std::size_t>(sp.index - 1)] = 0.0;
            s.df[static_cast<std::size_t>(sp.index - 1)] = 0.0;
        }
    }
    return true;
}

// One evaluation along a direction, at the two speeds (issue #2279): on Duals,
// and where that met a point a leading term begins at (dual.hpp, "Two
// speeds"), again on LeadDuals, whose answers are then the ones the shadow
// holds (f, df, gross and funcs, as dual_evaluate_ leaves them). The tie the
// context holds is that of the evaluation kept: one the pass on Duals met is
// put back to what it was before it, and the pass on LeadDuals meets its own.
// `ctx` is the thread's context, which a caller with many directions to
// evaluate looks up once.
bool NetworkModel::dual_evaluate_seeded_(DualShadow &s, DualContext &ctx, double t,
                                         const double *conc, const double *dconc, int seed_param,
                                         bool functions_only, bool with_deferred) {
    if (!s.eval) {
        return false;
    }
    if (!s.always_lead) {
        const bool tied_before = ctx.tied;
        const std::size_t branches_before = ctx.branches != nullptr ? ctx.branches->size() : 0;
        const std::uint64_t notes_before = ctx.lead_notes;
        if (!dual_evaluate_(s, t, conc, dconc, seed_param, functions_only, with_deferred)) {
            return false;
        }
        if (ctx.lead_notes == notes_before) {
            return true;
        }
        ctx.tied = tied_before;
        if (ctx.branches != nullptr) {
            ctx.branches->resize(branches_before);
        }
        if (ctx.hypots != nullptr) {
            ctx.hypots->calls.clear();
        }
    }
    if (!dual_lead_lane_(s)) {
        return false;
    }
    DualLane<LeadDual> &lead = *s.lead;
    // What an evaluation reads and may not set: an observable, where the
    // functions are not evaluated. The lane starts from the other's there.
    if (!(impl_->has_functions || functions_only)) {
        for (std::size_t j = 0; j < lead.observables.size(); ++j) {
            lead.observables[j] = LeadDual::input(s.observables[j].v, s.observables[j].d);
        }
    }
    ++s.lead_evaluations;
    if (!dual_evaluate_(lead, t, conc, dconc, seed_param, functions_only, with_deferred)) {
        return false;
    }
    // The answers change hands: every evaluation fills its lane's anew.
    if (!functions_only) {
        s.f.swap(lead.f);
        s.df.swap(lead.df);
        s.gross.swap(lead.gross);
    }
    for (std::size_t m = 0; m < s.funcs.size(); ++m) {
        s.funcs[m] = Dual(lead.funcs[m].v, lead.funcs[m].d);
    }
    return true;
}

// One column of a Jacobian, species `column` moving along `dconc`, at the two
// speeds as dual_evaluate_seeded_ runs them, for the functions that move along
// the column alone (DualShadow::moving): they are evaluated on Duals, in their
// order, and where that met a point a leading term begins at, again on
// LeadDuals, and the reactions on Duals from what they give. Every other
// function holds what it holds at the state with no direction: `dual_base`,
// from the fill's evaluation there, and `lead_base`, evaluated once a fill, at
// the first column that wants it (`lead_ready`). That is the evaluation of every
// function on Duals, and on LeadDuals, to the bit
// (test_dual_jacobian_leading_term.py): every derivative a function that does
// not read the species reads is 0, so it meets no tie, no leading term begins in
// it, and its value and derivative are those with no direction; the reactions
// read a value and a derivative alone (dual_reactions_). A fill of a model with
// many species, each read by a function of its own, evaluated every function in
// every column before: on Duals, and at a state with many species at 0 again on
// LeadDuals, which cost it 3.6 times the fill on Duals alone.
bool NetworkModel::dual_evaluate_column_(DualShadow &s, DualContext &ctx, double t,
                                         const double *conc, const double *dconc, int column,
                                         bool &lead_ready) {
    if (!s.eval) {
        return false;
    }
    auto &impl = *impl_;
    const auto &bindings = impl.shared->var_param_bindings;
    if (s.always_lead || ctx.branches != nullptr || !impl.has_functions || !dual_moving_(s) ||
        s.dual_base.size() != bindings.size()) {
        return dual_evaluate_seeded_(s, ctx, t, conc, dconc, -1, false, false);
    }
    const auto &moving = s.moving[static_cast<std::size_t>(column)];
    const bool tied_before = ctx.tied;
    const std::uint64_t notes_before = ctx.lead_notes;
    dual_sum_observables(impl, s, conc, dconc);
    for (std::size_t p = 0; p < bindings.size(); ++p) {
        s.params[static_cast<std::size_t>(bindings[p].second)] = s.dual_base[p];
    }
    std::copy(s.base_funcs.begin(), s.base_funcs.end(), s.funcs.begin());
    for (const int p : moving) {
        const auto &[func_idx, param_idx] = bindings[static_cast<std::size_t>(p)];
        const auto &fn = impl.functions[static_cast<std::size_t>(func_idx)];
        const int id = s.function_ids[static_cast<std::size_t>(func_idx)];
        if (fn.evaluator_id < 0 || id < 0 || fn.deferred) {
            continue;
        }
        const Dual val = s.eval->evaluate(id);
        s.params[static_cast<std::size_t>(param_idx)] = val;
        s.funcs[static_cast<std::size_t>(func_idx)] = val;
    }
    if (ctx.lead_notes == notes_before) {
        return dual_reactions_(s, conc, dconc);
    }
    if (!dual_lead_lane_(s)) {
        return false;
    }
    DualLane<LeadDual> &lead = *s.lead;
    if (!lead_ready) {
        if (!dual_evaluate_(lead, t, conc, nullptr, -1, true, false)) {
            return false;
        }
        s.lead_base.resize(bindings.size());
        for (std::size_t p = 0; p < bindings.size(); ++p) {
            s.lead_base[p] = lead.params[static_cast<std::size_t>(bindings[p].second)];
        }
        lead_ready = true;
    }
    // The ties kept are those met on LeadDuals, as dual_evaluate_seeded_ keeps
    // them: of the functions that move, as no other one meets one.
    ctx.tied = tied_before;
    ++s.lead_evaluations;
    dual_sum_observables(impl, lead, conc, dconc);
    for (const int p : moving) {
        const auto &[func_idx, param_idx] = bindings[static_cast<std::size_t>(p)];
        const auto &fn = impl.functions[static_cast<std::size_t>(func_idx)];
        const int id = lead.function_ids[static_cast<std::size_t>(func_idx)];
        if (fn.evaluator_id < 0 || id < 0 || fn.deferred) {
            continue;
        }
        const LeadDual val = lead.eval->evaluate(id);
        lead.params[static_cast<std::size_t>(param_idx)] = val;
        s.params[static_cast<std::size_t>(param_idx)] = Dual(val.v, val.d);
        s.funcs[static_cast<std::size_t>(func_idx)] = Dual(val.v, val.d);
    }
    for (const int p : moving) {
        lead.params[static_cast<std::size_t>(bindings[static_cast<std::size_t>(p)].second)] =
            s.lead_base[static_cast<std::size_t>(p)];
    }
    return dual_reactions_(s, conc, dconc);
}

long long NetworkModel::dual_lead_evaluations() {
    return impl_->dual_shadow ? impl_->dual_shadow->lead_evaluations : 0;
}

// Whether the duals' values at (t, conc) are compute_derivs()'s, to a few
// roundings of each species' terms: the check that this file follows the
// right-hand side, run at every fill. A value that is no number must be no
// number on both.
bool NetworkModel::dual_matches_rhs_(DualShadow &s, double t, const double *conc) {
    const int ns = n_species();
    s.rhs.assign(static_cast<std::size_t>(ns), 0.0);
    compute_derivs(t, conc, s.rhs.data());
    for (int i = 0; i < ns; ++i) {
        const double a = s.rhs[static_cast<std::size_t>(i)];
        const double b = s.f[static_cast<std::size_t>(i)];
        if (std::isnan(a) || std::isnan(b)) {
            if (std::isnan(a) != std::isnan(b)) {
                return false;
            }
            continue;
        }
        if (a == b) {
            continue;
        }
        if (!(std::abs(a - b) <= 1e-10 * s.gross[static_cast<std::size_t>(i)])) {
            return false;
        }
    }
    return true;
}

namespace {

// Run `body` with the dual context set to `tie` and cleared of ties, and give
// back whether one was met; the context is put back as it was.
template <class Body> bool with_tie(DualTie tie, bool *tied, Body &&body) {
    DualContext &ctx = dual_context();
    const DualContext saved = ctx;
    ctx.tie = tie;
    ctx.tied = false;
    bool ok = false;
    try {
        ok = body();
    } catch (...) {
        ctx = saved;
        throw;
    }
    const bool met = ctx.tied;
    ctx = saved;
    if (tied != nullptr) {
        *tied = met;
    }
    return ok;
}

} // namespace

namespace {

// Whether an evaluation from one side of a tie gives the values the state has:
// each the same to a few roundings of `scale` (a species' terms, or the value
// itself), no number where it is none. Where it does not, a law jumps there —
// `if(q > 0, 10, 0)` at q = 0 — and has no derivative along the direction, the
// same from either side or not.
bool dual_same_value(double base, double side, double scale) {
    if (std::isnan(base) || std::isnan(side)) {
        return std::isnan(base) && std::isnan(side);
    }
    return base == side || std::abs(side - base) <= 1e-12 * scale;
}

} // namespace

bool NetworkModel::dual_branches(double t, const double *conc, std::vector<DualBranch> &out) {
    DualShadow *s = dual_shadow_();
    out.clear();
    if (!s->eval) {
        return false;
    }
    return with_tie(DualTie::Value, nullptr, [&] {
        dual_context().branches = &out;
        return dual_evaluate_(*s, t, conc, nullptr, -1, false, false);
    });
}

bool NetworkModel::fill_dense_dual_jacobian(double t, const double *conc, double *jac, DualTie tie,
                                            bool *tied, bool *jumped,
                                            std::vector<char> *jumped_columns) {
    DualShadow *s = dual_shadow_();
    if (!s->eval) {
        return false;
    }
    const int ns = n_species();
    bool any_jump = false;
    std::vector<char> column_jumps(static_cast<std::size_t>(ns), 0);
    std::vector<double> seed(static_cast<std::size_t>(ns), 0.0);
    std::vector<double> J(static_cast<std::size_t>(ns) * static_cast<std::size_t>(ns), 0.0);
    const bool ok = with_tie(tie, tied, [&] {
        // The values at the state, with no direction: checked against the
        // right-hand side, and what an evaluation from a side is held to.
        if (!dual_evaluate_(*s, t, conc, nullptr, -1, false, false) ||
            !dual_matches_rhs_(*s, t, conc)) {
            return false;
        }
        const std::vector<double> base = s->f;
        const std::vector<double> scale = s->gross;
        // What a column holds the functions that do not move along it to
        // (dual_evaluate_column_).
        const auto &bindings = impl_->shared->var_param_bindings;
        s->dual_base.resize(bindings.size());
        for (std::size_t p = 0; p < bindings.size(); ++p) {
            s->dual_base[p] = s->params[static_cast<std::size_t>(bindings[p].second)];
        }
        s->base_funcs = s->funcs;
        DualContext &ctx = dual_context();
        bool lead_ready = false; // DualShadow::lead_base, at this state
        for (int j = 0; j < ns; ++j) {
            seed[static_cast<std::size_t>(j)] = 1.0;
            const bool done = dual_evaluate_column_(*s, ctx, t, conc, seed.data(), j, lead_ready);
            seed[static_cast<std::size_t>(j)] = 0.0;
            if (!done) {
                return false;
            }
            // A law whose value jumps where species j crosses the state: the
            // column is the derivative of the branch on that side, as the
            // column at the state is the branch's at the state, and the column
            // is reported (`jumped_columns`). A steady state that species j
            // moves away from as a parameter moves crosses the jump and has no
            // derivative; one held where it is (a state parked on the jump by
            // laws of its own) does (ss_confirm_dual_sides).
            bool jumps = false;
            for (int i = 0; tie != DualTie::Value && i < ns && !jumps; ++i) {
                jumps = !dual_same_value(base[static_cast<std::size_t>(i)],
                                         s->f[static_cast<std::size_t>(i)],
                                         scale[static_cast<std::size_t>(i)]);
            }
            column_jumps[static_cast<std::size_t>(j)] = jumps ? 1 : 0;
            any_jump = any_jump || jumps;
            std::copy(s->df.begin(), s->df.end(), J.begin() + static_cast<std::ptrdiff_t>(j) * ns);
        }
        return true;
    });
    if (!ok) {
        return false;
    }
    std::copy(J.begin(), J.end(), jac);
    if (jumped != nullptr) {
        *jumped = any_jump;
    }
    if (jumped_columns != nullptr) {
        *jumped_columns = std::move(column_jumps);
    }
    return true;
}

bool NetworkModel::fill_dual_dfdp(double t, const double *conc, int param_idx0, double *out,
                                  DualTie tie, bool *tied) {
    DualShadow *s = dual_shadow_();
    if (!s->eval || param_idx0 < 0 || param_idx0 >= static_cast<int>(impl_->parameters.size())) {
        return false;
    }
    const int ns = n_species();
    bool jumps = false;
    const bool ok = with_tie(tie, tied, [&] {
        if (!dual_evaluate_(*s, t, conc, nullptr, -1, false, false) ||
            !dual_matches_rhs_(*s, t, conc)) {
            return false;
        }
        const std::vector<double> base = s->f;
        const std::vector<double> scale = s->gross;
        if (!dual_evaluate_seeded_(*s, dual_context(), t, conc, nullptr, param_idx0, false,
                                   false)) {
            return false;
        }
        for (int i = 0; tie != DualTie::Value && i < ns && !jumps; ++i) {
            jumps = !dual_same_value(base[static_cast<std::size_t>(i)],
                                     s->f[static_cast<std::size_t>(i)],
                                     scale[static_cast<std::size_t>(i)]);
        }
        return true;
    });
    if (!ok) {
        return false;
    }
    if (jumps) {
        std::fill(out, out + ns, std::numeric_limits<double>::quiet_NaN());
    } else {
        std::copy(s->df.begin(), s->df.begin() + ns, out);
    }
    return true;
}

bool NetworkModel::dual_function_derivatives(double t, const double *conc, const double *dconc,
                                             int param_idx0, double *out, DualTie tie, bool *tied) {
    DualShadow *s = dual_shadow_();
    if (!s->eval || param_idx0 >= static_cast<int>(impl_->parameters.size())) {
        return false;
    }
    std::vector<Dual> base;
    const bool ok = with_tie(tie, tied, [&] {
        if (!dual_evaluate_(*s, t, conc, nullptr, -1, false, false) ||
            !dual_matches_rhs_(*s, t, conc) ||
            !dual_evaluate_(*s, t, conc, nullptr, -1, true, true)) {
            return false;
        }
        base = s->funcs;
        return dual_evaluate_seeded_(*s, dual_context(), t, conc, dconc, param_idx0, true, true);
    });
    if (!ok) {
        return false;
    }
    for (std::size_t m = 0; m < s->funcs.size(); ++m) {
        const Dual &v = s->funcs[m];
        const double b = base[m].v;
        const bool jumps =
            tie != DualTie::Value && !dual_same_value(b, v.v, std::max(std::abs(b), std::abs(v.v)));
        out[m] = std::isfinite(v.v) && !jumps ? v.d : std::numeric_limits<double>::quiet_NaN();
    }
    return true;
}

bool NetworkModel::dual_rhs_along(double t, const double *conc, const DualAlong &along,
                                  DualHypots &hypots, std::vector<double> *f,
                                  std::vector<double> *scale, std::vector<double> *df) {
    DualShadow *s = dual_shadow_();
    if (!s->eval) {
        return false;
    }
    const bool ok = with_tie(DualTie::Value, nullptr, [&] {
        DualContext &ctx = dual_context();
        ctx.hypots = &hypots;
        hypots.calls.clear();
        // The time moves in the arguments alone, which are read off a Dual.
        return along.dt != 0.0 ? dual_evaluate_(*s, t, conc, along.dconc, along.param_idx0, false,
                                                false, along.dt)
                               : dual_evaluate_seeded_(*s, ctx, t, conc, along.dconc,
                                                       along.param_idx0, false, false);
    });
    if (!ok || !dual_matches_rhs_(*s, t, conc)) {
        return false;
    }
    if (f != nullptr) {
        *f = s->f;
    }
    if (scale != nullptr) {
        *scale = s->gross;
    }
    if (df != nullptr) {
        *df = s->df;
    }
    return true;
}

bool NetworkModel::dual_expression_derivative(int expr_id, double t, const double *conc,
                                              DualDirection along, int idx0, double *value,
                                              double *derivative) {
    DualShadow *s = dual_shadow_();
    if (!s->eval || expr_id < 0) {
        return false;
    }
    // Zero but for the species that moves, which is put back below.
    std::vector<double> &dconc = s->direction;
    dconc.resize(static_cast<std::size_t>(n_species()), 0.0);
    if (along == DualDirection::Species) {
        dconc.at(static_cast<std::size_t>(idx0)) = 1.0;
    }
    const ReadPlan &reads = kept_read_plan({expr_id});
    const int seed_param = along == DualDirection::Parameter ? idx0 : -1;
    const double dt = along == DualDirection::Time ? 1.0 : 0.0;

    // On one lane: the functions, then the expression that reads them.
    const auto evaluate_on = [&](auto &lane, Dual &out) {
        auto [it, fresh] = lane.expression_ids.try_emplace(expr_id, -1);
        if (fresh) {
            try {
                it->second =
                    lane.eval->compile_preprocessed(impl_->evaluator->preprocessed_expr(expr_id));
            } catch (const std::exception &) {
                // A name the dual evaluator does not hold: it stays -1.
            }
        }
        if (it->second < 0 || !dual_evaluate_(lane, t, conc, dconc.data(), seed_param, true, true,
                                              dt, /*names_move=*/true, &reads)) {
            return false;
        }
        for (const auto &sp : impl_->species) {
            if (seed_param >= 0 && sp.volume_param_idx0 >= 0 &&
                lane.params[static_cast<std::size_t>(sp.volume_param_idx0)].d != 0.0) {
                return false;
            }
        }
        const auto val = lane.eval->evaluate(it->second);
        out = Dual(val.v, val.d);
        return true;
    };

    Dual out;
    bool tied = false;
    const bool ok = with_tie(DualTie::Value, &tied, [&] {
        DualContext &ctx = dual_context();
        const std::uint64_t notes_before = ctx.lead_notes;
        if (!evaluate_on(static_cast<DualLane<Dual> &>(*s), out)) {
            return false;
        }
        // Again on LeadDuals where a leading term begins, as
        // dual_evaluate_seeded_ does.
        if (ctx.lead_notes != notes_before) {
            ctx.tied = false;
            return dual_lead_lane_(*s) && evaluate_on(*s->lead, out);
        }
        return true;
    });
    if (along == DualDirection::Species) {
        dconc[static_cast<std::size_t>(idx0)] = 0.0;
    }
    if (!ok || tied || !std::isfinite(out.v) || !std::isfinite(out.d)) {
        return false;
    }
    *value = out.v;
    *derivative = out.d;
    return true;
}

} // namespace bngsim
