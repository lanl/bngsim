// The comparisons of the events' triggers. See held_comparisons.hpp.

#include "held_comparisons.hpp"

#include <algorithm>
#include <utility>

namespace bngsim {

HeldComparisons::HeldComparisons(NetworkModel &model, const HeldPlan &plan, Compile compile)
    : model_(model), roots_(plan.event_roots), compile_(std::move(compile)),
      root_of_(static_cast<std::size_t>(model.n_events()), -1), compiled_(roots_.size()) {
    for (std::size_t k = 0; k < roots_.size(); ++k) {
        if (roots_[k].comparisons.empty())
            continue;
        root_of_[static_cast<std::size_t>(roots_[k].event_idx)] = static_cast<int>(k);
        any_ = true;
    }
}

std::size_t HeldComparisons::count(std::size_t root) const {
    return std::min(roots_[root].comparisons.size(), most);
}

bool HeldComparisons::is_whole(std::size_t root) const {
    const HeldEventRoot &of = roots_[root];
    return of.has_residual && of.comparisons.size() == 1 &&
           of.comparisons.front().residual_expr == of.residual_expr;
}

bool HeldComparisons::holds(std::size_t root, std::size_t comparison, int side) const {
    const HeldComparison &c = planned(root, comparison);
    return side == 0 ? c.holds_on : (side > 0 ? c.holds_above : c.holds_below);
}

const HeldComparisons::Compiled &HeldComparisons::compiled(std::size_t root,
                                                           std::size_t comparison) const {
    std::vector<Compiled> &of_root = compiled_[root];
    for (std::size_t c = of_root.size(); c < roots_[root].comparisons.size(); ++c) {
        const HeldComparison &planned = roots_[root].comparisons[c];
        Compiled one;
        one.residual_id = compile_(planned.residual_expr);
        if (!planned.gt_expr.empty() && planned.gt_expr != "0")
            one.gt_id = compile_(planned.gt_expr);
        for (const HeldPartial &p : planned.gx)
            one.gx_ids.push_back(compile_(p.expr));
        of_root.push_back(std::move(one));
    }
    return of_root[comparison];
}

double HeldComparisons::residual(std::size_t root, std::size_t comparison) const {
    return model_.evaluator().evaluate(compiled(root, comparison).residual_id);
}

HeldNormal HeldComparisons::read(std::size_t root, std::size_t comparison) const {
    const Compiled &c = compiled(root, comparison);
    return held_read_normal(model_, c.residual_id, c.gt_id, planned(root, comparison).gx, c.gx_ids);
}

// Its text is compiled once.
int HeldComparisons::expression(std::size_t root, const Given &given) {
    const auto [at, is_new] = triggers_.try_emplace({root, given}, -1);
    if (is_new) {
        const HeldEventRoot &of = roots_[root];
        std::string text = of.around.front();
        for (std::size_t c = 0; c < of.comparisons.size(); ++c) {
            if (c < most && given.has(c))
                text += (given.holds >> c & 1U) != 0 ? "1" : "0";
            else
                text += "(" + of.comparisons[c].text + ")";
            text += of.around[c + 1];
        }
        at->second = compile_(text);
    }
    return at->second;
}

} // namespace bngsim
